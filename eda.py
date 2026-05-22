#!/usr/bin/env python3
"""Lightweight EDA for the KDD PCVR parquet data.

Streaming mode: scans parquet files in batches without storing per-row
row_sets, so full training data (~1M rows) fits in platform memory limits.

Sections produced
-----------------
1. Column Groups               — overview counts
2. Label Distribution          — positive rate
3. Sparse Feature Summary      — user_int / item_int cardinality & coverage
4. Dense Feature Length Summary
5. Sequence Feature Summary    — avg_len_pos / avg_len_neg / len_ratio
6. Candidate → Sequence Hard-Hit Matrix
7. ID-Like Candidate Checks
8. Safer Hard-Hit Candidates   — hit_rate_pos / hit_rate_neg / lift
9. Feature Presence Lift       — per-feature pos_rate when present vs overall
10. Reading Notes
"""

from __future__ import annotations

import argparse
import math
import os
import random
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

import pyarrow as pa
import pyarrow.parquet as pq


DOMAIN_PREFIXES = (
    "domain_a_seq_",
    "domain_b_seq_",
    "domain_c_seq_",
    "domain_d_seq_",
)

RESERVOIR_MAX = 20_000


def feature_suffix(col: str) -> int:
    try:
        return int(col.rsplit("_", 1)[-1])
    except ValueError:
        return -1


def find_parquets(path: str, all_files: bool = False) -> list[str]:
    if os.path.isdir(path):
        files = sorted(str(p) for p in Path(path).glob("*.parquet"))
        if not files:
            raise FileNotFoundError(f"No parquet files found in {path}")
        return files if all_files else [files[0]]
    return [path]


def count_source_rows(paths: list[str]) -> int:
    total = 0
    for path in paths:
        total += pq.ParquetFile(path).metadata.num_rows
    return total


def to_values(value: Any) -> list[int]:
    if value is None:
        return []
    if isinstance(value, list):
        out = []
        for item in value:
            if item is None:
                continue
            try:
                iv = int(item)
            except (TypeError, ValueError):
                continue
            if iv > 0:
                out.append(iv)
        return out
    try:
        iv = int(value)
    except (TypeError, ValueError):
        return []
    return [iv] if iv > 0 else []


def dense_length(value: Any) -> int:
    if value is None:
        return 0
    if isinstance(value, list):
        return len(value)
    return 1


def quantiles(values: list[int], qs: Iterable[float]) -> dict[float, float]:
    if not values:
        return {q: 0.0 for q in qs}
    sorted_values = sorted(values)
    n = len(sorted_values)
    out = {}
    for q in qs:
        idx = min(n - 1, max(0, int(round((n - 1) * q))))
        out[q] = float(sorted_values[idx])
    return out


def is_time_like(values: set[int]) -> bool:
    if len(values) < 100:
        return False
    sample = sorted(values)
    lo = sample[max(0, int(len(sample) * 0.01) - 1)]
    hi = sample[min(len(sample) - 1, int(len(sample) * 0.99))]
    return lo > 1_000_000_000 and hi < 2_200_000_000


def pct(n: int, d: int) -> str:
    return f"{(100.0 * n / d):.2f}%" if d else "0.00%"


def fmt_lift(lift: float) -> str:
    if lift == 0.0:
        return "—"
    if math.isinf(lift):
        return "∞"
    return f"{min(lift, 9.99):.3f}"


def markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(lines)


# ─────────────────────────── Streaming aggregators ─────────────────────────


class UniqueTracker:
    """Bounded set of unique int values."""

    def __init__(self, cap: int) -> None:
        self.cap = cap
        self.values: set[int] = set()
        self.truncated = False

    def add_values(self, vals: Iterable[int]) -> None:
        if self.truncated:
            return
        for v in vals:
            if len(self.values) >= self.cap:
                self.truncated = True
                return
            self.values.add(v)

    @property
    def size(self) -> int:
        return len(self.values)


class LengthReservoir:
    """Fixed-memory reservoir for length quantiles."""

    def __init__(self, max_samples: int = RESERVOIR_MAX, rng: random.Random | None = None) -> None:
        self.max_samples = max_samples
        self.samples: list[int] = []
        self.total_seen = 0
        self._rng = rng or random.Random(42)

    def add(self, length: int) -> None:
        self.total_seen += 1
        if len(self.samples) < self.max_samples:
            self.samples.append(length)
            return
        j = self._rng.randint(0, self.total_seen - 1)
        if j < self.max_samples:
            self.samples[j] = length


@dataclass
class ColumnAggregator:
    """Incremental stats for one int/seq column."""

    unique_cap: int
    track_presence: bool = False
    row_count: int = 0
    non_empty: int = 0
    len_sum: float = 0.0
    max_len: int = 0
    scalar_max_len: int = 0
    min_value: Optional[int] = None
    max_value: Optional[int] = None
    unique: UniqueTracker = field(default_factory=lambda: UniqueTracker(200_000))
    len_reservoir: LengthReservoir = field(default_factory=LengthReservoir)
    present_pos: int = 0
    present_neg: int = 0
    present_total: int = 0
    len_sum_pos: float = 0.0
    len_count_pos: int = 0
    len_sum_neg: float = 0.0
    len_count_neg: int = 0

    def __post_init__(self) -> None:
        self.unique = UniqueTracker(self.unique_cap)
        self.len_reservoir = LengthReservoir()

    def update(self, value: Any, is_pos: bool, is_neg: bool) -> None:
        self.row_count += 1
        vals = to_values(value)
        ln = len(vals)
        self.scalar_max_len = max(self.scalar_max_len, ln)
        if ln > 0:
            self.non_empty += 1
        self.len_sum += ln
        self.len_reservoir.add(ln)
        self.max_len = max(self.max_len, ln)
        if vals:
            self.unique.add_values(vals)
            v_min, v_max = min(vals), max(vals)
            if self.min_value is None or v_min < self.min_value:
                self.min_value = v_min
            if self.max_value is None or v_max > self.max_value:
                self.max_value = v_max
        if is_pos and ln > 0:
            self.len_sum_pos += ln
            self.len_count_pos += 1
        if is_neg and ln > 0:
            self.len_sum_neg += ln
            self.len_count_neg += 1
        if self.track_presence and ln > 0:
            self.present_total += 1
            if is_pos:
                self.present_pos += 1
            elif is_neg:
                self.present_neg += 1

    def finalize(self) -> dict[str, Any]:
        qs = quantiles(self.len_reservoir.samples, (0.5, 0.9, 0.99))
        return {
            "non_empty": self.non_empty,
            "unique": self.unique.size,
            "unique_truncated": self.unique.truncated,
            "avg_len": self.len_sum / max(1, self.row_count),
            "p50_len": qs[0.5],
            "p90_len": qs[0.9],
            "p99_len": qs[0.99],
            "max_len": self.max_len,
            "min_value": self.min_value,
            "max_value": self.max_value,
            "time_like": is_time_like(self.unique.values),
            "avg_len_pos": (
                self.len_sum_pos / self.len_count_pos if self.len_count_pos else 0.0
            ),
            "avg_len_neg": (
                self.len_sum_neg / self.len_count_neg if self.len_count_neg else 0.0
            ),
            "scalar_max_len": self.scalar_max_len,
            "present_pos": self.present_pos,
            "present_neg": self.present_neg,
            "present_total": self.present_total,
        }


@dataclass
class DenseColAggregator:
    """Incremental stats for one dense list column."""

    row_count: int = 0
    non_empty: int = 0
    len_sum: float = 0.0
    max_len: int = 0
    len_reservoir: LengthReservoir = field(default_factory=LengthReservoir)

    def update(self, value: Any) -> None:
        self.row_count += 1
        ln = dense_length(value)
        if ln > 0:
            self.non_empty += 1
        self.len_sum += ln
        self.len_reservoir.add(ln)
        self.max_len = max(self.max_len, ln)

    def finalize(self) -> dict[str, Any]:
        qs = quantiles(self.len_reservoir.samples, (0.5, 0.9, 0.99))
        return {
            "non_empty": self.non_empty,
            "avg_len": self.len_sum / max(1, self.row_count),
            "p50_len": qs[0.5],
            "p90_len": qs[0.9],
            "p99_len": qs[0.99],
            "max_len": self.max_len,
        }


@dataclass
class HardHitAggregator:
    """Hit stats for one (candidate, sequence) pair."""

    unique_cap: int
    hit_n: int = 0
    denom: int = 0
    hit_pos_n: int = 0
    hit_pos_denom: int = 0
    hit_neg_n: int = 0
    hit_neg_denom: int = 0
    cand_unique: UniqueTracker = field(default_factory=lambda: UniqueTracker(200_000))
    seq_unique: UniqueTracker = field(default_factory=lambda: UniqueTracker(200_000))

    def __post_init__(self) -> None:
        self.cand_unique = UniqueTracker(self.unique_cap)
        self.seq_unique = UniqueTracker(self.unique_cap)

    def update_row(
        self,
        cand_set: set[int],
        seq_set: set[int],
        is_pos: bool,
        is_neg: bool,
    ) -> None:
        if cand_set:
            self.cand_unique.add_values(cand_set)
        if seq_set:
            self.seq_unique.add_values(seq_set)
        if not cand_set:
            return
        self.denom += 1
        if is_pos:
            self.hit_pos_denom += 1
        elif is_neg:
            self.hit_neg_denom += 1
        if cand_set & seq_set:
            self.hit_n += 1
            if is_pos:
                self.hit_pos_n += 1
            elif is_neg:
                self.hit_neg_n += 1

    def finalize(self, seq_time_like: bool) -> dict[str, Any]:
        cand_vals = self.cand_unique.values
        seq_vals = self.seq_unique.values
        inter = len(cand_vals & seq_vals)
        union = len(cand_vals | seq_vals) or 1
        hr_pos = self.hit_pos_n / self.hit_pos_denom if self.hit_pos_denom else 0.0
        hr_neg = self.hit_neg_n / self.hit_neg_denom if self.hit_neg_denom else 0.0
        if hr_neg > 0.001:
            lift_hit = hr_pos / hr_neg
        else:
            lift_hit = 10.0 if hr_pos > 0 else 0.0
        return {
            "hit_rate": self.hit_n / self.denom if self.denom else 0.0,
            "hit_n": self.hit_n,
            "denom": self.denom,
            "candidate_unique": self.cand_unique.size,
            "sequence_unique": self.seq_unique.size,
            "jaccard": inter / union,
            "intersection": inter,
            "time_like": seq_time_like,
            "hit_rate_pos": hr_pos,
            "hit_rate_neg": hr_neg,
            "hit_lift": lift_hit,
            "cand_unique_truncated": self.cand_unique.truncated,
            "seq_unique_truncated": self.seq_unique.truncated,
        }


@dataclass
class EdaStreamState:
    """Holds all incremental EDA state across batches."""

    unique_cap: int
    cols: list[str]
    id_cols: list[str]
    label_cols: list[str]
    user_int_cols: list[str]
    item_int_cols: list[str]
    user_dense_cols: list[str]
    seq_cols: list[str]
    candidate_cols: list[str]
    col_aggs: dict[str, ColumnAggregator] = field(default_factory=dict)
    dense_aggs: dict[str, DenseColAggregator] = field(default_factory=dict)
    hard_hit: dict[tuple[str, str], HardHitAggregator] = field(default_factory=dict)
    label_counts: Counter = field(default_factory=Counter)
    rows_inspected: int = 0
    pos_count: int = 0
    neg_count: int = 0

    @classmethod
    def from_schema(cls, cols: list[str], unique_cap: int) -> EdaStreamState:
        id_cols = [c for c in ("user_id", "item_id") if c in cols]
        label_cols = [c for c in ("label_type", "label_time", "timestamp") if c in cols]
        user_int_cols = sorted(
            [c for c in cols if c.startswith("user_int_feats_")],
            key=feature_suffix,
        )
        item_int_cols = sorted(
            [c for c in cols if c.startswith("item_int_feats_")],
            key=feature_suffix,
        )
        user_dense_cols = sorted(
            [c for c in cols if c.startswith("user_dense_feats_")],
            key=feature_suffix,
        )
        seq_cols = sorted(
            [c for c in cols if any(c.startswith(p) for p in DOMAIN_PREFIXES)],
            key=lambda c: (c.split("_seq_", 1)[0], feature_suffix(c)),
        )
        candidate_cols = (["item_id"] if "item_id" in cols else []) + item_int_cols

        state = cls(
            unique_cap=unique_cap,
            cols=cols,
            id_cols=id_cols,
            label_cols=label_cols,
            user_int_cols=user_int_cols,
            item_int_cols=item_int_cols,
            user_dense_cols=user_dense_cols,
            seq_cols=seq_cols,
            candidate_cols=candidate_cols,
        )
        for col in user_int_cols + item_int_cols + seq_cols:
            state.col_aggs[col] = ColumnAggregator(
                unique_cap=unique_cap,
                track_presence=(col in user_int_cols or col in item_int_cols),
            )
        for col in user_dense_cols:
            state.dense_aggs[col] = DenseColAggregator()
        for cand in candidate_cols:
            for seq in seq_cols:
                state.hard_hit[(cand, seq)] = HardHitAggregator(unique_cap=unique_cap)
        return state


def _batch_column_pylist(batch: pa.RecordBatch, col: str) -> list[Any]:
    if col not in batch.schema.names:
        return [None] * batch.num_rows
    return batch.column(col).to_pylist()


def process_batch(batch: pa.RecordBatch, state: EdaStreamState) -> int:
    """Process one Arrow batch; return number of rows handled."""
    n = batch.num_rows
    if n == 0:
        return 0

    labels = _batch_column_pylist(batch, "label_type")
    sparse_cols = state.user_int_cols + state.item_int_cols + state.seq_cols
    col_py: dict[str, list[Any]] = {
        c: _batch_column_pylist(batch, c) for c in sparse_cols
    }
    dense_py: dict[str, list[Any]] = {
        c: _batch_column_pylist(batch, c) for c in state.user_dense_cols
    }
    cand_py: dict[str, list[Any]] = {
        c: _batch_column_pylist(batch, c) for c in state.candidate_cols
    }

    for i in range(n):
        label = labels[i]
        is_pos = label == 2
        is_neg = label == 1
        if label is not None:
            state.label_counts[label] += 1
        if is_pos:
            state.pos_count += 1
        elif is_neg:
            state.neg_count += 1

        for col in sparse_cols:
            state.col_aggs[col].update(col_py[col][i], is_pos, is_neg)
        for col in state.user_dense_cols:
            state.dense_aggs[col].update(dense_py[col][i])

        cand_sets = {
            c: set(to_values(cand_py[c][i])) for c in state.candidate_cols
        }
        seq_sets = {
            s: set(to_values(col_py[s][i])) for s in state.seq_cols
        }
        for (cand, seq), agg in state.hard_hit.items():
            agg.update_row(cand_sets[cand], seq_sets[seq], is_pos, is_neg)

    state.rows_inspected += n
    return n


def stream_parquet_files(
    paths: list[str],
    state: EdaStreamState,
    *,
    batch_size: int,
    max_rows: int,
    progress_every: int,
) -> None:
    """Scan all parquet files in batches."""
    rows_done = 0
    last_progress = 0
    for file_idx, path in enumerate(paths):
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=batch_size):
            if max_rows and rows_done >= max_rows:
                return
            record = batch
            if max_rows:
                remaining = max_rows - rows_done
                if record.num_rows > remaining:
                    record = record.slice(0, remaining)
            n = process_batch(record, state)
            rows_done += n
            while rows_done - last_progress >= progress_every:
                last_progress += progress_every
                print(f"Processed {rows_done} rows", flush=True)
            if max_rows and rows_done >= max_rows:
                return
        if file_idx == 0 or (file_idx + 1) % 50 == 0 or file_idx + 1 == len(paths):
            print(
                f"EDA file {file_idx + 1}/{len(paths)}: {path} "
                f"(rows so far: {rows_done})",
                flush=True,
            )
    if rows_done > last_progress:
        print(f"Processed {rows_done} rows", flush=True)


def build_report(
    state: EdaStreamState,
    *,
    data_path: str,
    parquet_paths: list[str],
    source_rows: int,
    batch_size: int,
    unique_cap: int,
    top_k: int,
) -> str:
    """Assemble markdown report from finalized stream state."""
    n = state.rows_inspected
    n_labeled = state.pos_count + state.neg_count
    overall_pos_rate = state.pos_count / n_labeled if n_labeled else 0.0

    col_final = {c: state.col_aggs[c].finalize() for c in state.col_aggs}

    label_rows = [
        [key, count, pct(count, n)]
        for key, count in sorted(state.label_counts.items(), key=lambda x: str(x[0]))
    ]

    group_rows = [
        ["rows inspected", n],
        ["source parquet files", len(parquet_paths)],
        ["source parquet rows", source_rows],
        ["columns", len(state.cols)],
        ["id columns", len(state.id_cols)],
        ["label/time columns", len(state.label_cols)],
        ["user_int columns", len(state.user_int_cols)],
        ["item_int columns", len(state.item_int_cols)],
        ["user_dense columns", len(state.user_dense_cols)],
        ["sequence columns", len(state.seq_cols)],
    ]

    sparse_rows = []
    for group_name, group_cols in (
        ("user_int", state.user_int_cols),
        ("item_int", state.item_int_cols),
    ):
        for col in group_cols:
            s = col_final[col]
            uniq_note = " (cap)" if s["unique_truncated"] else ""
            sparse_rows.append([
                group_name,
                col,
                s["non_empty"],
                pct(s["non_empty"], n),
                f'{s["unique"]}{uniq_note}',
                f'{s["avg_len"]:.2f}',
                s["max_len"],
                s["min_value"],
                s["max_value"],
            ])

    dense_rows = []
    for col in state.user_dense_cols:
        s = state.dense_aggs[col].finalize()
        dense_rows.append([
            col,
            s["non_empty"],
            pct(s["non_empty"], n),
            f'{s["avg_len"]:.2f}',
            int(s["p50_len"]),
            int(s["p90_len"]),
            int(s["p99_len"]),
            s["max_len"],
        ])

    seq_rows = []
    for col in state.seq_cols:
        s = col_final[col]
        avg_pos = s["avg_len_pos"]
        avg_neg = s["avg_len_neg"]
        len_ratio = avg_pos / avg_neg if avg_neg > 0 else 0.0
        uniq_note = " (cap)" if s["unique_truncated"] else ""
        seq_rows.append([
            col,
            s["non_empty"],
            pct(s["non_empty"], n),
            f'{s["unique"]}{uniq_note}',
            f'{s["avg_len"]:.2f}',
            int(s["p50_len"]),
            int(s["p90_len"]),
            int(s["p99_len"]),
            s["max_len"],
            "yes" if s["time_like"] else "",
            f"{avg_pos:.1f}",
            f"{avg_neg:.1f}",
            f"{len_ratio:.3f}",
        ])

    hard_hit_rows = []
    for (cand, seq), agg in state.hard_hit.items():
        seq_time = col_final[seq]["time_like"]
        row = agg.finalize(seq_time)
        row["candidate"] = cand
        row["sequence"] = seq
        hard_hit_rows.append(row)

    hard_hit_rows_sorted = sorted(
        hard_hit_rows,
        key=lambda r: (r["hit_rate"], r["intersection"], r["jaccard"]),
        reverse=True,
    )
    hard_hit_table = []
    for row in hard_hit_rows_sorted[:top_k]:
        hard_hit_table.append([
            row["candidate"],
            row["sequence"],
            f'{row["hit_rate"]:.4f}',
            row["hit_n"],
            row["denom"],
            row["candidate_unique"],
            row["sequence_unique"],
            f'{row["jaccard"]:.6f}',
            row["intersection"],
            "yes" if row["time_like"] else "",
        ])

    id_like_rows = []
    for row in hard_hit_rows_sorted:
        if row["candidate"] == "item_id" or row["candidate_unique"] > 500:
            if row["sequence_unique"] > 10_000 and (
                row["hit_n"] > 0 or row["intersection"] > 0
            ):
                id_like_rows.append([
                    row["candidate"],
                    row["sequence"],
                    f'{row["hit_rate"]:.4f}',
                    row["hit_n"],
                    row["candidate_unique"],
                    row["sequence_unique"],
                    f'{row["jaccard"]:.6f}',
                    row["intersection"],
                    "yes" if row["time_like"] else "",
                ])
        if len(id_like_rows) >= 40:
            break

    candidate_suggestions = [
        r for r in hard_hit_rows_sorted
        if not r["time_like"]
        and r["candidate"] != "item_id"
        and r["candidate_unique"] <= 500
        and r["hit_rate"] >= 0.05
    ]
    candidate_suggestions.sort(
        key=lambda r: (r["hit_lift"], r["hit_rate"]), reverse=True
    )
    candidate_suggestions = candidate_suggestions[:30]
    suggestion_rows = [[
        r["candidate"],
        r["sequence"],
        f'{r["hit_rate"]:.4f}',
        r["candidate_unique"],
        r["sequence_unique"],
        f'{r["jaccard"]:.6f}',
        r["intersection"],
        f'{r["hit_rate_pos"]:.4f}',
        f'{r["hit_rate_neg"]:.4f}',
        fmt_lift(r["hit_lift"]),
    ] for r in candidate_suggestions]

    feat_lift_rows: list[list[Any]] = []
    for gname, gcols in (("user_int", state.user_int_cols), ("item_int", state.item_int_cols)):
        for col in gcols:
            s = col_final[col]
            if s["scalar_max_len"] > 1:
                continue
            if s["present_total"] < 5:
                continue
            cond = s["present_pos"] / s["present_total"]
            lift = cond / overall_pos_rate if overall_pos_rate > 0 else 0.0
            feat_lift_rows.append([
                gname,
                col,
                pct(s["non_empty"], n),
                f"{cond:.4f}",
                f"{overall_pos_rate:.4f}",
                fmt_lift(lift),
            ])
    feat_lift_rows.sort(
        key=lambda r: abs(float(r[5]) - 1) if r[5] not in ("—", "∞") else 0,
        reverse=True,
    )
    feat_lift_rows = feat_lift_rows[:40]

    scan_note = (
        f"full ({n} rows)" if n >= source_rows else f"partial ({n}/{source_rows} rows)"
    )
    lines = [
        "# PCVR EDA Report",
        "",
        f"- Data: `{data_path}`",
        f"- Parquet files scanned: `{len(parquet_paths)}`",
        f"- First parquet: `{parquet_paths[0]}`",
        f"- Scan mode: `streaming` (batch_size={batch_size}, unique_cap={unique_cap})",
        f"- Rows inspected: `{n}` ({scan_note})",
        f"- Source rows in scanned files: `{source_rows}`",
        "",
        "## Column Groups",
        "",
        markdown_table(["metric", "value"], group_rows),
        "",
    ]

    if label_rows:
        lines.extend([
            "## Label Distribution",
            "",
            markdown_table(["label_type", "count", "ratio"], label_rows),
            "",
        ])

    lines.extend([
        "## Sparse Feature Summary",
        "",
        (
            "Unique counts may show `(cap)` when the column exceeded "
            f"`unique_cap={unique_cap}` distinct values."
        ),
        "",
        markdown_table(
            ["group", "column", "non_empty", "coverage", "unique", "avg_len", "max_len", "min", "max"],
            sparse_rows,
        ),
        "",
        "## Dense Feature Length Summary",
        "",
        markdown_table(
            ["column", "non_empty", "coverage", "avg_len", "p50", "p90", "p99", "max_len"],
            dense_rows,
        ),
        "",
        "## Sequence Feature Summary",
        "",
        (
            "Columns `avg_len_pos` / `avg_len_neg` are average sequence length for positive "
            "(label=2) and negative (label=1) rows respectively. "
            "`len_ratio` = avg_len_pos / avg_len_neg; values > 1 mean positive users "
            "have longer histories (supports expanding seq_max_lens for this domain)."
        ),
        "",
        markdown_table(
            [
                "column", "non_empty", "coverage", "unique",
                "avg_len", "p50", "p90", "p99", "max_len", "time_like",
                "avg_len_pos", "avg_len_neg", "len_ratio",
            ],
            seq_rows,
        ),
        "",
        "## Candidate To Sequence Hard-Hit Matrix",
        "",
        "A hit means at least one positive candidate value appears in the same row's sequence field.",
        "",
        markdown_table(
            [
                "candidate",
                "sequence",
                "hit_rate",
                "hit_n",
                "denom",
                "cand_unique",
                "seq_unique",
                "jaccard",
                "intersection",
                "time_like",
            ],
            hard_hit_table,
        ),
        "",
        "## ID-Like Candidate Checks",
        "",
        "This section is useful for checking whether raw candidate IDs share an encoding space with high-cardinality sequence fields.",
        "",
        markdown_table(
            ["candidate", "sequence", "hit_rate", "hit_n", "cand_unique", "seq_unique", "jaccard", "intersection", "time_like"],
            id_like_rows,
        ),
        "",
        "## Safer Hard-Hit Candidates",
        "",
        (
            "These pairs exclude time-like sequence columns, raw `item_id`, and very "
            "high-cardinality candidate columns. "
            "**Sorted by `hit_lift`** (= hit_rate_pos / hit_rate_neg). "
            "A lift >> 1 means the attribute match strongly predicts label=2 — "
            "direct evidence that A2 `--use_attr_hit_features` will help."
        ),
        "",
        markdown_table(
            [
                "candidate", "sequence", "hit_rate",
                "cand_unique", "seq_unique", "jaccard", "intersection",
                "hit_rate_pos", "hit_rate_neg", "hit_lift",
            ],
            suggestion_rows,
        ),
        "",
        "## Feature Presence Lift by Label",
        "",
        (
            f"For each scalar int feature: among rows where the feature is **present** (non-zero), "
            f"what fraction are label=2? Compared against the overall positive rate "
            f"`{overall_pos_rate:.4f}` ({state.pos_count} pos / {n_labeled} labeled rows). "
            "**Sorted by |lift − 1|**; values > 1 mean presence correlates with conversion, "
            "< 1 means absence correlates with conversion."
        ),
        "",
        markdown_table(
            ["group", "column", "coverage", "pos_rate_when_present", "overall_pos_rate", "lift"],
            feat_lift_rows,
        ),
        "",
        "## Reading Notes",
        "",
        "- Treat raw `item_id` hard hits as suspicious unless hit rate and Jaccard are both meaningfully nonzero.",
        "- Prefer item attribute/category hits when candidate cardinality is moderate and sequence hit rate is stable.",
        "- Time-like sequence columns are detected by timestamp-like value ranges and should not be used as ID matches.",
        "- For model experiments, add hard-hit features as zero-init residuals first, not as new tokens, to preserve RankMixer token geometry.",
        "- **hit_lift > 1.2** in 'Safer Hard-Hit Candidates' is a strong signal to include that pair in `--use_attr_hit_features`.",
        "- **len_ratio > 1.1** in 'Sequence Feature Summary' supports expanding seq_max_lens for that domain.",
        "- **Feature lift > 1.3 or < 0.7** in 'Feature Presence Lift' indicates a feature worth investigating for DIN / interaction modeling.",
        "- Full-data streaming EDA: set `RUN_EDA=0` on subsequent training runs after the report is generated.",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EDA over PCVR parquet data.")
    parser.add_argument(
        "--data",
        default="baseline/kdd_code/tent-rec-chal/docs/demo_1000.parquet",
        help="Parquet file or directory containing parquet files.",
    )
    parser.add_argument(
        "--output",
        default="baseline/kdd_code/tent-rec-chal/docs/eda_report.md",
        help="Markdown report path.",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=0,
        help="Row cap across all files (0 = scan all rows via streaming).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16384,
        help="Rows per Arrow batch when streaming parquet files.",
    )
    parser.add_argument(
        "--unique-cap",
        type=int,
        default=200_000,
        help="Max distinct values tracked per column (prevents OOM on huge seq vocab).",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=100_000,
        help="Print progress to stdout every N rows processed.",
    )
    parser.add_argument(
        "--all-files",
        action="store_true",
        help="If --data is a directory, read every parquet file instead of only the first.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=80,
        help="Number of candidate-to-sequence hard-hit pairs to report.",
    )
    parser.add_argument(
        "--print-report",
        action="store_true",
        help="Print the full markdown report to stdout after writing it.",
    )
    args = parser.parse_args()

    parquet_paths = find_parquets(args.data, all_files=args.all_files)
    source_rows = count_source_rows(parquet_paths)
    print(
        f"EDA streaming: {len(parquet_paths)} file(s), "
        f"source_rows={source_rows}, max_rows={args.max_rows or 'all'}, "
        f"batch_size={args.batch_size}",
        flush=True,
    )

    pf0 = pq.ParquetFile(parquet_paths[0])
    schema_cols = pf0.schema_arrow.names
    state = EdaStreamState.from_schema(schema_cols, unique_cap=args.unique_cap)

    stream_parquet_files(
        parquet_paths,
        state,
        batch_size=args.batch_size,
        max_rows=args.max_rows,
        progress_every=args.progress_every,
    )

    report = build_report(
        state,
        data_path=args.data,
        parquet_paths=parquet_paths,
        source_rows=source_rows,
        batch_size=args.batch_size,
        unique_cap=args.unique_cap,
        top_k=args.top_k,
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report, encoding="utf-8")
    print(f"Wrote {output_path}")
    if args.print_report:
        print("\n========== BEGIN PCVR EDA REPORT ==========")
        print(report)
        print("========== END PCVR EDA REPORT ==========\n")


if __name__ == "__main__":
    main()
