#!/usr/bin/env python3
"""Inspect TAAC parquet columns for structure-design decisions.

This script is intentionally independent from the training loop. It samples one
or more parquet files, prints per-column statistics, and can optionally enrich
the report with ``schema.json`` metadata.

Example:
    python3 analyze_dataset_columns.py \
        --data /path/to/demo_1000.parquet \
        --schema /path/to/schema.json \
        --out-md column_report.md \
        --out-json column_report.json
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


SEQ_ROLE_MAP: Dict[str, Dict[str, Any]] = {
    'seq_a': {'item': 38, 'action': 40, 'stat': list(range(42, 46))},
    'seq_b': {'item': 69, 'action': 68, 'stat': list(range(70, 80))},
    'seq_c': {'item': 29, 'action': 28, 'stat': list(range(30, 38))},
    'seq_d': {'item': None, 'action': 17, 'stat': list(range(18, 26))},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Sample TAAC parquet columns and summarize feature behavior.')
    parser.add_argument('--data', required=True,
                        help='Parquet file or directory containing *.parquet files.')
    parser.add_argument('--schema', default=None,
                        help='Optional schema.json used by baseline/dataset.py.')
    parser.add_argument('--max-files', type=int, default=1,
                        help='Maximum parquet files to sample from a directory.')
    parser.add_argument('--max-row-groups', type=int, default=2,
                        help='Maximum row groups per sampled file.')
    parser.add_argument('--sample-rows', type=int, default=2000,
                        help='Maximum rows to load in total.')
    parser.add_argument('--max-list-values', type=int, default=20000,
                        help='Maximum flattened list values analyzed per column.')
    parser.add_argument('--topk', type=int, default=8,
                        help='Top value count shown per column.')
    parser.add_argument('--out-md', default=None,
                        help='Optional markdown report path.')
    parser.add_argument('--out-json', default=None,
                        help='Optional JSON report path.')
    return parser.parse_args()


def parquet_files(path: str, max_files: int) -> List[str]:
    if os.path.isdir(path):
        files = sorted(glob.glob(os.path.join(path, '*.parquet')))
    else:
        files = [path]
    if not files:
        raise FileNotFoundError(f'No parquet files found under {path}')
    return files[:max_files]


def read_sample_table(
    files: List[str],
    max_row_groups: int,
    sample_rows: int,
) -> pa.Table:
    batches: List[pa.RecordBatch] = []
    rows = 0
    for file_path in files:
        pf = pq.ParquetFile(file_path)
        rg_ids = list(range(min(pf.metadata.num_row_groups, max_row_groups)))
        for batch in pf.iter_batches(row_groups=rg_ids, batch_size=min(sample_rows, 4096)):
            if rows >= sample_rows:
                break
            if rows + batch.num_rows > sample_rows:
                batch = batch.slice(0, sample_rows - rows)
            batches.append(batch)
            rows += batch.num_rows
        if rows >= sample_rows:
            break
    if not batches:
        raise RuntimeError('No rows were sampled from parquet input.')
    return pa.Table.from_batches(batches)


def load_schema_meta(schema_path: Optional[str]) -> Dict[str, Dict[str, Any]]:
    if not schema_path:
        return {}
    with open(schema_path, 'r', encoding='utf-8') as f:
        raw = json.load(f)

    meta: Dict[str, Dict[str, Any]] = {}
    for fid, vocab_size, dim in raw.get('user_int', []):
        meta[f'user_int_feats_{fid}'] = {
            'schema_group': 'user_int', 'fid': fid,
            'vocab_size': vocab_size, 'dim': dim,
        }
    for fid, vocab_size, dim in raw.get('item_int', []):
        meta[f'item_int_feats_{fid}'] = {
            'schema_group': 'item_int', 'fid': fid,
            'vocab_size': vocab_size, 'dim': dim,
        }
    for fid, dim in raw.get('user_dense', []):
        meta[f'user_dense_feats_{fid}'] = {
            'schema_group': 'user_dense', 'fid': fid, 'dim': dim,
        }
    for domain, cfg in raw.get('seq', {}).items():
        prefix = cfg.get('prefix')
        ts_fid = cfg.get('ts_fid')
        for fid, vocab_size in cfg.get('features', []):
            role = infer_seq_role(domain, fid, ts_fid)
            meta[f'{prefix}_{fid}'] = {
                'schema_group': 'seq', 'domain': domain, 'fid': fid,
                'vocab_size': vocab_size, 'role': role,
            }
    return meta


def infer_group_and_fid(name: str) -> Tuple[str, Optional[int], Optional[str]]:
    patterns = [
        (r'^user_int_feats_(\d+)$', 'user_int'),
        (r'^user_dense_feats_(\d+)$', 'user_dense'),
        (r'^item_int_feats_(\d+)$', 'item_int'),
        (r'^domain_a_seq_(\d+)$', 'seq_a'),
        (r'^domain_b_seq_(\d+)$', 'seq_b'),
        (r'^domain_c_seq_(\d+)$', 'seq_c'),
        (r'^domain_d_seq_(\d+)$', 'seq_d'),
    ]
    for pattern, group in patterns:
        m = re.match(pattern, name)
        if m:
            fid = int(m.group(1))
            return ('seq' if group.startswith('seq_') else group, fid,
                    group if group.startswith('seq_') else None)
    if name in {'user_id', 'item_id', 'label_type', 'label_time', 'timestamp'}:
        return 'meta', None, None
    return 'unknown', None, None


def infer_seq_role(domain: str, fid: int, ts_fid: Optional[int] = None) -> str:
    if ts_fid is not None and fid == ts_fid:
        return 'time'
    cfg = SEQ_ROLE_MAP.get(domain, {})
    if cfg.get('item') == fid:
        return 'item'
    if cfg.get('action') == fid:
        return 'action'
    if fid in cfg.get('stat', []):
        return 'stat'
    return 'other'


def safe_float_values(values: Iterable[Any], limit: int) -> List[float]:
    out: List[float] = []
    for v in values:
        if v is None:
            continue
        if isinstance(v, (list, tuple)):
            for x in v:
                if x is None:
                    continue
                try:
                    out.append(float(x))
                except (TypeError, ValueError):
                    pass
                if len(out) >= limit:
                    return out
        else:
            try:
                out.append(float(v))
            except (TypeError, ValueError):
                pass
        if len(out) >= limit:
            return out
    return out


def quantile(values: np.ndarray, q: float) -> Optional[float]:
    if values.size == 0:
        return None
    return float(np.quantile(values, q))


def maybe_int(v: Optional[float]) -> Optional[Any]:
    if v is None or not math.isfinite(v):
        return v
    if abs(v - round(v)) < 1e-9:
        return int(round(v))
    return round(v, 6)


def top_values(raw_values: Iterable[Any], topk: int, list_limit: int) -> List[Tuple[Any, int]]:
    c: Counter[Any] = Counter()
    seen = 0
    for v in raw_values:
        vals = v if isinstance(v, list) else [v]
        for x in vals:
            if x is None:
                continue
            if isinstance(x, float):
                key: Any = round(x, 6)
            else:
                key = x
            c[key] += 1
            seen += 1
            if seen >= list_limit:
                return c.most_common(topk)
    return c.most_common(topk)


def analyze_column(
    name: str,
    column: pa.ChunkedArray,
    field_type: pa.DataType,
    schema_meta: Dict[str, Dict[str, Any]],
    max_list_values: int,
    topk: int,
) -> Dict[str, Any]:
    values = column.to_pylist()
    n = len(values)
    nulls = sum(v is None for v in values)
    group, fid, domain = infer_group_and_fid(name)
    meta = dict(schema_meta.get(name, {}))
    if 'schema_group' in meta:
        group = meta['schema_group']
    if meta.get('domain'):
        domain = meta['domain']
    if meta.get('fid') is not None:
        fid = meta['fid']

    is_list = pa.types.is_list(field_type) or pa.types.is_large_list(field_type)
    role = meta.get('role')
    if role is None and group == 'seq' and domain is not None and fid is not None:
        role = infer_seq_role(domain, fid)

    row: Dict[str, Any] = {
        'column': name,
        'arrow_type': str(field_type),
        'group': group,
        'domain': domain,
        'fid': fid,
        'role': role,
        'rows': n,
        'null_rate': round(nulls / max(n, 1), 6),
        'vocab_size': meta.get('vocab_size'),
        'dim': meta.get('dim'),
        'is_list': is_list,
    }

    if is_list:
        lengths = np.array([len(v) if isinstance(v, list) else 0 for v in values], dtype=np.int64)
        row.update({
            'len_min': int(lengths.min()) if lengths.size else 0,
            'len_mean': round(float(lengths.mean()), 4) if lengths.size else 0.0,
            'len_p50': maybe_int(quantile(lengths, 0.50)),
            'len_p95': maybe_int(quantile(lengths, 0.95)),
            'len_max': int(lengths.max()) if lengths.size else 0,
            'empty_rate': round(float((lengths == 0).mean()), 6) if lengths.size else 0.0,
        })
        flat = np.array(safe_float_values(values, max_list_values), dtype=np.float64)
    else:
        flat = np.array(safe_float_values(values, max_list_values), dtype=np.float64)

    if flat.size:
        nonzero = flat != 0
        positive = flat > 0
        negative = flat < 0
        approx_unique = len(set(flat.tolist()))
        value_min = float(flat.min())
        value_max = float(flat.max())
        if (
            row['group'] == 'seq'
            and row.get('role') in {None, 'other'}
            and value_min > 1_500_000_000
            and value_max < 2_100_000_000
        ):
            # Demo parquet can be inspected without schema.json. In that case
            # timestamp side-info columns look like high-cardinality IDs unless
            # we mark Unix-second ranges explicitly.
            row['role'] = 'time_like'
            row['is_unix_time_like'] = True
        row.update({
            'value_min': maybe_int(value_min),
            'value_mean': maybe_int(float(flat.mean())),
            'value_p50': maybe_int(quantile(flat, 0.50)),
            'value_p95': maybe_int(quantile(flat, 0.95)),
            'value_max': maybe_int(value_max),
            'zero_rate': round(float((~nonzero).mean()), 6),
            'positive_rate': round(float(positive.mean()), 6),
            'negative_rate': round(float(negative.mean()), 6),
            'approx_unique_in_sample': approx_unique,
        })
        vocab_size = row.get('vocab_size')
        if isinstance(vocab_size, int) and vocab_size > 0:
            row['oob_high_rate'] = round(float((flat >= vocab_size).mean()), 6)
    else:
        row.update({
            'value_min': None, 'value_mean': None, 'value_p50': None,
            'value_p95': None, 'value_max': None, 'zero_rate': None,
            'positive_rate': None, 'negative_rate': None,
            'approx_unique_in_sample': 0,
        })

    row['top_values'] = top_values(values, topk=topk, list_limit=max_list_values)
    return row


def summarize_findings(rows: List[Dict[str, Any]]) -> List[str]:
    lines: List[str] = []
    by_group = Counter(r['group'] for r in rows)
    lines.append('## Quick Findings')
    lines.append('')
    lines.append('- Column groups: ' + ', '.join(f'{k}={v}' for k, v in sorted(by_group.items())))

    label_row = next((r for r in rows if r['column'] == 'label_type'), None)
    if label_row is not None:
        label_counts = ', '.join(f'{k}:{v}' for k, v in label_row.get('top_values', []))
        lines.append(f'- label_type distribution in sample: {label_counts}')

    seq_rows = [r for r in rows if r['group'] == 'seq']
    if seq_rows:
        by_domain = Counter(r.get('domain') for r in seq_rows)
        by_role = Counter(r.get('role') for r in seq_rows)
        lines.append('- Sequence domains: ' + ', '.join(f'{k}={v}' for k, v in sorted(by_domain.items())))
        lines.append('- Inferred sequence roles: ' + ', '.join(f'{k}={v}' for k, v in sorted(by_role.items())))
        long_cols = sorted(
            seq_rows,
            key=lambda r: (r.get('len_p95') or 0, r.get('len_mean') or 0),
            reverse=True,
        )[:8]
        lines.append('- Longest sequence-like columns by p95 length: ' +
                     ', '.join(f"{r['column']} p95={r.get('len_p95')}" for r in long_cols))

    sparse_cols = [
        r for r in rows
        if r.get('zero_rate') is not None and r['zero_rate'] > 0.8
    ]
    if sparse_cols:
        sample = sorted(sparse_cols, key=lambda r: r['zero_rate'], reverse=True)[:8]
        lines.append('- Very sparse columns: ' +
                     ', '.join(f"{r['column']} zero={r['zero_rate']}" for r in sample))

    high_card = [
        r for r in rows
        if (r.get('approx_unique_in_sample') or 0) >= 100
        and r.get('value_max') is not None
        and (r.get('value_max') or 0) > 10000
    ]
    if high_card:
        sample = sorted(high_card, key=lambda r: r['approx_unique_in_sample'], reverse=True)[:8]
        lines.append('- High-cardinality candidates: ' +
                     ', '.join(f"{r['column']} uniq~{r['approx_unique_in_sample']}" for r in sample))

    lines.append('')
    return lines


def markdown_table(rows: List[Dict[str, Any]]) -> List[str]:
    cols = [
        'column', 'group', 'domain', 'role', 'arrow_type', 'len_mean',
        'len_p95', 'empty_rate', 'value_min', 'value_p50', 'value_p95',
        'value_max', 'zero_rate', 'approx_unique_in_sample', 'vocab_size',
    ]
    lines = ['## Column Report', '']
    lines.append('| ' + ' | '.join(cols) + ' |')
    lines.append('| ' + ' | '.join(['---'] * len(cols)) + ' |')
    for r in rows:
        vals = []
        for c in cols:
            v = r.get(c)
            if isinstance(v, float):
                vals.append(str(round(v, 6)))
            elif v is None:
                vals.append('')
            else:
                vals.append(str(v).replace('|', '\\|'))
        lines.append('| ' + ' | '.join(vals) + ' |')
    lines.append('')
    return lines


def print_console_summary(rows: List[Dict[str, Any]]) -> None:
    for line in summarize_findings(rows):
        print(line)
    print('Top suspicious columns for structure work:')
    candidates = sorted(
        rows,
        key=lambda r: (
            r.get('group') == 'seq',
            r.get('approx_unique_in_sample') or 0,
            r.get('len_p95') or 0,
        ),
        reverse=True,
    )[:20]
    for r in candidates:
        print(
            f"- {r['column']}: group={r['group']} domain={r.get('domain')} "
            f"role={r.get('role')} type={r['arrow_type']} "
            f"len_p95={r.get('len_p95')} max={r.get('value_max')} "
            f"zero={r.get('zero_rate')} uniq~{r.get('approx_unique_in_sample')}"
        )


def main() -> None:
    args = parse_args()
    files = parquet_files(args.data, args.max_files)
    table = read_sample_table(
        files=files,
        max_row_groups=args.max_row_groups,
        sample_rows=args.sample_rows,
    )
    schema_meta = load_schema_meta(args.schema)

    rows = []
    for field in table.schema:
        rows.append(analyze_column(
            name=field.name,
            column=table[field.name],
            field_type=field.type,
            schema_meta=schema_meta,
            max_list_values=args.max_list_values,
            topk=args.topk,
        ))

    print(f'Sampled rows: {table.num_rows}')
    print(f'Sampled files: {files}')
    print(f'Columns: {len(rows)}')
    print_console_summary(rows)

    if args.out_json:
        with open(args.out_json, 'w', encoding='utf-8') as f:
            json.dump(rows, f, ensure_ascii=False, indent=2)
        print(f'JSON report written to {args.out_json}')

    if args.out_md:
        md_lines = []
        md_lines.append('# TAAC Dataset Column Analysis')
        md_lines.append('')
        md_lines.append(f'- Sampled rows: {table.num_rows}')
        md_lines.append(f'- Sampled files: {", ".join(files)}')
        md_lines.append(f'- Columns: {len(rows)}')
        md_lines.append('')
        md_lines.extend(summarize_findings(rows))
        md_lines.extend(markdown_table(rows))
        with open(args.out_md, 'w', encoding='utf-8') as f:
            f.write('\n'.join(md_lines))
        print(f'Markdown report written to {args.out_md}')


if __name__ == '__main__':
    main()
