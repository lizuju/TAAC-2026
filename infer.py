"""PCVRHyFormer inference entry point.

Loads a checkpoint directory produced by ``trainer.py`` and writes predictions
for a Parquet directory or file. The script intentionally rebuilds the model
from checkpoint sidecar files (``schema.json`` and ``train_config.json``) so
training and inference stay aligned on feature layout and hyperparameters.
"""

import argparse
import csv
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader

from dataset import FeatureSchema, NUM_TIME_BUCKETS, PCVRParquetDataset
from model import ModelInput, PCVRHyFormer
from utils import create_logger, set_seed


def build_feature_specs(
    schema: FeatureSchema,
    per_position_vocab_sizes: List[int],
) -> List[Tuple[int, int, int]]:
    """Build feature_specs in the same order as schema.entries."""
    specs: List[Tuple[int, int, int]] = []
    for fid, offset, length in schema.entries:
        vocab_size = max(per_position_vocab_sizes[offset:offset + length])
        specs.append((vocab_size, offset, length))
    return specs


def first_env(*names: str) -> Optional[str]:
    """Return the first non-empty environment variable value."""
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    return None


def parse_seq_max_lens(raw: Optional[str]) -> Dict[str, int]:
    """Parse ``seq_a:256,seq_b:256`` into a dict."""
    result: Dict[str, int] = {}
    if not raw:
        return result
    for pair in raw.split(','):
        if not pair.strip():
            continue
        key, value = pair.split(':', 1)
        result[key.strip()] = int(value.strip())
    return result


def resolve_checkpoint_dir(path: str) -> str:
    """Accept either a checkpoint directory or a direct ``model.pt`` path."""
    p = Path(path)
    if p.is_file():
        return str(p.parent)
    return str(p)


def find_latest_model_path(root: str) -> str:
    """Find a usable model.pt from a checkpoint file or directory.

    Preference order:
    1. Direct model.pt path.
    2. <root>/model.pt.
    3. Newest <root>/*best_model/model.pt.
    4. Newest <root>/**/model.pt.
    """
    if os.path.isfile(root):
        return root

    direct = os.path.join(root, 'model.pt')
    if os.path.exists(direct):
        return direct

    best_matches = glob_model_paths(root, pattern='*.best_model')
    if best_matches:
        return best_matches[0]

    all_matches = glob_model_paths(root, pattern='*')
    if all_matches:
        return all_matches[0]

    raise FileNotFoundError(f"Cannot find model.pt under checkpoint path: {root}")


def glob_model_paths(root: str, pattern: str) -> List[str]:
    paths = list(Path(root).glob(f'{pattern}/model.pt'))
    paths += list(Path(root).glob(f'{pattern}/**/model.pt'))
    unique = sorted({str(p) for p in paths}, key=lambda p: os.path.getmtime(p), reverse=True)
    return unique


def load_train_config(ckpt_dir: str) -> Dict[str, Any]:
    cfg_path = os.path.join(ckpt_dir, 'train_config.json')
    if not os.path.exists(cfg_path):
        logging.warning("train_config.json not found in %s; using infer defaults", ckpt_dir)
        return {}
    with open(cfg_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def resolve_schema_path(args: argparse.Namespace, ckpt_dir: str) -> str:
    if args.schema_path:
        schema_path = args.schema_path
    else:
        ckpt_schema = os.path.join(ckpt_dir, 'schema.json')
        data_schema = os.path.join(args.data_dir, 'schema.json')
        schema_path = ckpt_schema if os.path.exists(ckpt_schema) else data_schema
    if not os.path.exists(schema_path):
        raise FileNotFoundError(f"schema.json not found: {schema_path}")
    return schema_path


def resolve_ns_groups_path(
    train_config: Dict[str, Any],
    ckpt_dir: str,
    explicit_path: Optional[str],
) -> Optional[str]:
    """Resolve NS group JSON path from CLI or train_config.

    Empty strings and missing files mean "use singleton groups", matching
    ``train.py`` behavior.
    """
    raw_path = explicit_path
    if raw_path is None:
        raw_path = train_config.get('ns_groups_json')
    if not raw_path:
        return None
    if not os.path.isabs(raw_path):
        raw_path = os.path.join(ckpt_dir, raw_path)
    if os.path.exists(raw_path):
        return raw_path
    logging.warning("ns_groups_json not found at %s; using singleton groups", raw_path)
    return None


def build_ns_groups(
    dataset: PCVRParquetDataset,
    ns_groups_path: Optional[str],
) -> Tuple[List[List[int]], List[List[int]]]:
    if ns_groups_path:
        logging.info("Loading NS groups from %s", ns_groups_path)
        with open(ns_groups_path, 'r', encoding='utf-8') as f:
            ns_groups_cfg = json.load(f)
        user_fid_to_idx = {
            fid: i for i, (fid, _, _) in enumerate(dataset.user_int_schema.entries)
        }
        item_fid_to_idx = {
            fid: i for i, (fid, _, _) in enumerate(dataset.item_int_schema.entries)
        }
        user_ns_groups = [
            [user_fid_to_idx[f] for f in fids]
            for fids in ns_groups_cfg['user_ns_groups'].values()
        ]
        item_ns_groups = [
            [item_fid_to_idx[f] for f in fids]
            for fids in ns_groups_cfg['item_ns_groups'].values()
        ]
        return user_ns_groups, item_ns_groups

    logging.info("No NS groups JSON found, using singleton groups")
    user_ns_groups = [[i] for i in range(len(dataset.user_int_schema.entries))]
    item_ns_groups = [[i] for i in range(len(dataset.item_int_schema.entries))]
    return user_ns_groups, item_ns_groups


def cfg_value(
    args: argparse.Namespace,
    train_config: Dict[str, Any],
    name: str,
    default: Any,
) -> Any:
    value = getattr(args, name, None)
    if value is not None:
        return value
    return train_config.get(name, default)


def build_model(
    dataset: PCVRParquetDataset,
    train_config: Dict[str, Any],
    ns_groups_path: Optional[str],
    args: argparse.Namespace,
) -> PCVRHyFormer:
    user_ns_groups, item_ns_groups = build_ns_groups(dataset, ns_groups_path)
    user_int_feature_specs = build_feature_specs(
        dataset.user_int_schema, dataset.user_int_vocab_sizes)
    item_int_feature_specs = build_feature_specs(
        dataset.item_int_schema, dataset.item_int_vocab_sizes)

    use_time_buckets = cfg_value(args, train_config, 'use_time_buckets', True)
    model_args = {
        "user_int_feature_specs": user_int_feature_specs,
        "item_int_feature_specs": item_int_feature_specs,
        "user_dense_dim": dataset.user_dense_schema.total_dim,
        "item_dense_dim": dataset.item_dense_schema.total_dim,
        "seq_vocab_sizes": dataset.seq_domain_vocab_sizes,
        "user_ns_groups": user_ns_groups,
        "item_ns_groups": item_ns_groups,
        "d_model": cfg_value(args, train_config, 'd_model', 64),
        "emb_dim": cfg_value(args, train_config, 'emb_dim', 64),
        "num_queries": cfg_value(args, train_config, 'num_queries', 1),
        "num_hyformer_blocks": cfg_value(args, train_config, 'num_hyformer_blocks', 2),
        "num_heads": cfg_value(args, train_config, 'num_heads', 4),
        "seq_encoder_type": cfg_value(args, train_config, 'seq_encoder_type', 'transformer'),
        "hidden_mult": cfg_value(args, train_config, 'hidden_mult', 4),
        "dropout_rate": cfg_value(args, train_config, 'dropout_rate', 0.01),
        "seq_top_k": cfg_value(args, train_config, 'seq_top_k', 50),
        "seq_causal": cfg_value(args, train_config, 'seq_causal', False),
        "action_num": cfg_value(args, train_config, 'action_num', 1),
        "num_time_buckets": NUM_TIME_BUCKETS if use_time_buckets else 0,
        "rank_mixer_mode": cfg_value(args, train_config, 'rank_mixer_mode', 'full'),
        "use_rope": cfg_value(args, train_config, 'use_rope', False),
        "rope_base": cfg_value(args, train_config, 'rope_base', 10000.0),
        "emb_skip_threshold": cfg_value(args, train_config, 'emb_skip_threshold', 0),
        "seq_id_threshold": cfg_value(args, train_config, 'seq_id_threshold', 10000),
        "ns_tokenizer_type": cfg_value(args, train_config, 'ns_tokenizer_type', 'rankmixer'),
        "user_ns_tokens": cfg_value(args, train_config, 'user_ns_tokens', 0),
        "item_ns_tokens": cfg_value(args, train_config, 'item_ns_tokens', 0),
    }
    logging.info("Model args: %s", model_args)
    return PCVRHyFormer(**model_args)


def batch_to_device(batch: Dict[str, Any], device: str) -> Dict[str, Any]:
    device_batch: Dict[str, Any] = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            device_batch[key] = value.to(device, non_blocking=True)
        else:
            device_batch[key] = value
    return device_batch


def make_model_input(device_batch: Dict[str, Any], device: str) -> ModelInput:
    seq_domains = device_batch['_seq_domains']
    seq_data: Dict[str, torch.Tensor] = {}
    seq_lens: Dict[str, torch.Tensor] = {}
    seq_time_buckets: Dict[str, torch.Tensor] = {}
    for domain in seq_domains:
        seq_data[domain] = device_batch[domain]
        seq_lens[domain] = device_batch[f'{domain}_len']
        batch_size = device_batch[domain].shape[0]
        seq_len = device_batch[domain].shape[2]
        seq_time_buckets[domain] = device_batch.get(
            f'{domain}_time_bucket',
            torch.zeros(batch_size, seq_len, dtype=torch.long, device=device),
        )
    return ModelInput(
        user_int_feats=device_batch['user_int_feats'],
        item_int_feats=device_batch['item_int_feats'],
        user_dense_feats=device_batch['user_dense_feats'],
        item_dense_feats=device_batch['item_dense_feats'],
        seq_data=seq_data,
        seq_lens=seq_lens,
        seq_time_buckets=seq_time_buckets,
    )


def autocast_context(device: str, amp_dtype: str):
    if device.startswith('cuda') and amp_dtype != 'none':
        dtype = torch.float16 if amp_dtype == 'fp16' else torch.bfloat16
        return torch.autocast(device_type='cuda', dtype=dtype)
    return torch.autocast(device_type='cpu', enabled=False)


def iter_predictions(
    model: PCVRHyFormer,
    loader: DataLoader,
    device: str,
    amp_dtype: str,
    warmup_batches: int,
    max_batches: int,
) -> Iterable[Tuple[List[Any], List[Any], List[float], int, Optional[float]]]:
    """Yield predictions and optional per-batch model latency in milliseconds."""
    seen_batches = 0
    with torch.inference_mode():
        for batch in loader:
            if max_batches > 0 and seen_batches >= max_batches:
                break
            device_batch = batch_to_device(batch, device)
            model_input = make_model_input(device_batch, device)

            if device.startswith('cuda'):
                torch.cuda.synchronize()
            start = time.perf_counter()
            with autocast_context(device, amp_dtype):
                logits, _ = model.predict(model_input)
                probs = torch.sigmoid(logits.squeeze(-1))
            if device.startswith('cuda'):
                torch.cuda.synchronize()
            latency_ms = (time.perf_counter() - start) * 1000.0

            probs_list = probs.detach().float().cpu().tolist()
            seen_batches += 1
            latency_for_stats = None if seen_batches <= warmup_batches else latency_ms
            yield (
                list(batch['user_id']),
                list(batch['item_id']),
                probs_list,
                len(probs_list),
                latency_for_stats,
            )


class PredictionWriter:
    """Writer for official JSON output, with CSV/Parquet fallback modes."""

    def __init__(self, output_path: str) -> None:
        if os.path.isdir(output_path):
            output_path = os.path.join(output_path, 'predictions.json')
        self.output_path = output_path
        self._want_parquet = output_path.lower().endswith('.parquet')
        self._want_json = output_path.lower().endswith('.json')
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        self._fh = None
        self._writer = None
        self._pq_writer = None
        self._json_predictions: Dict[str, float] = {}
        if self._want_json:
            pass
        elif self._want_parquet:
            import pyarrow as pa
            import pyarrow.parquet as pq

            self._pa = pa
            self._pq = pq
        else:
            self._fh = open(output_path, 'w', newline='', encoding='utf-8')
            self._writer = csv.writer(self._fh)
            self._writer.writerow(['user_id', 'item_id', 'prediction'])

    def write_batch(
        self,
        user_ids: List[Any],
        item_ids: List[Any],
        predictions: List[float],
    ) -> None:
        if self._want_json:
            # Official evaluation expects {"predictions": {user_id: probability}}.
            # JSON object keys are strings, matching the organizer starter.
            for user_id, pred in zip(user_ids, predictions):
                self._json_predictions[str(user_id)] = float(pred)
        elif self._want_parquet:
            table = self._pa.table({
                'user_id': user_ids,
                'item_id': item_ids,
                'prediction': predictions,
            })
            if self._pq_writer is None:
                self._pq_writer = self._pq.ParquetWriter(self.output_path, table.schema)
            self._pq_writer.write_table(table)
        else:
            assert self._writer is not None
            self._writer.writerows(zip(user_ids, item_ids, predictions))

    def close(self) -> None:
        if self._want_json:
            with open(self.output_path, 'w', encoding='utf-8') as f:
                json.dump({"predictions": self._json_predictions}, f)
        if self._pq_writer is not None:
            self._pq_writer.close()
        if self._fh is not None:
            self._fh.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PCVRHyFormer Inference")
    default_data_dir = first_env(
        'EVAL_DATA_PATH',
        'TEST_DATA_PATH',
        'PREDICT_DATA_PATH',
        'INFER_DATA_PATH',
        'TRAIN_DATA_PATH',
    )
    default_ckpt_path = first_env(
        'MODEL_OUTPUT_PATH',
        'PREDICT_MODEL_PATH',
        'MODEL_PATH',
        'CKPT_PATH',
        'TRAIN_CKPT_PATH',
    )
    default_result_dir = first_env('EVAL_RESULT_PATH')
    default_output_path = (
        os.path.join(default_result_dir, 'predictions.json')
        if default_result_dir
        else first_env(
        'PREDICT_OUTPUT_PATH',
        'OUTPUT_PATH',
        'RESULT_PATH',
        'SUBMISSION_PATH',
        ) or 'predictions.json'
    )
    default_log_dir = first_env(
        'EVAL_RESULT_PATH',
        'PREDICT_LOG_PATH',
        'EVAL_LOG_PATH',
        'INFER_LOG_PATH',
        'TRAIN_LOG_PATH',
    ) or '.'

    parser.add_argument('--data_dir', type=str, default=default_data_dir,
                        help='Inference Parquet directory/file. Defaults to platform data env vars.')
    parser.add_argument('--schema_path', type=str, default=None,
                        help='Schema JSON path. Defaults to <ckpt_dir>/schema.json, then <data_dir>/schema.json.')
    parser.add_argument('--ckpt_path', type=str, default=default_ckpt_path,
                        help='Checkpoint directory/root or direct path to model.pt. Defaults to platform ckpt env vars.')
    parser.add_argument('--output_path', type=str, default=default_output_path,
                        help='Prediction output path. Official default is <EVAL_RESULT_PATH>/predictions.json. Also supports .csv/.parquet.')
    parser.add_argument('--log_dir', type=str, default=default_log_dir,
                        help='Log directory.')
    parser.add_argument('--batch_size', type=int, default=None,
                        help='Inference batch size. Defaults to train_config batch_size, then 256.')
    parser.add_argument('--num_workers', type=int, default=None,
                        help='Inference DataLoader workers. Defaults to train_config num_workers, then 16.')
    parser.add_argument('--seq_max_lens', type=str, default=None,
                        help='Override sequence truncation, e.g. seq_a:128,seq_b:128,seq_c:256,seq_d:256.')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--amp_dtype', type=str, default='none', choices=['none', 'fp16', 'bf16'],
                        help='Optional inference autocast. Default preserves FP32 numerics.')
    parser.add_argument('--compile', action='store_true',
                        help='Enable torch.compile for the model. Useful only when many batches are scored.')
    parser.add_argument('--warmup_batches', type=int, default=5,
                        help='Batches excluded from reported latency stats only; predictions are still written.')
    parser.add_argument('--max_batches', type=int, default=0,
                        help='Stop after N raw batches for smoke/latency tests; 0 means all data.')
    parser.add_argument('--ns_groups_json', type=str, default=None,
                        help='Override NS groups JSON path. Defaults to train_config sidecar.')
    parser.add_argument('--seed', type=int, default=42)

    # Optional model overrides for emergency compatibility. Leave unset for
    # normal checkpoint inference so train_config drives model construction.
    parser.add_argument('--d_model', type=int, default=None)
    parser.add_argument('--emb_dim', type=int, default=None)
    parser.add_argument('--num_queries', type=int, default=None)
    parser.add_argument('--num_hyformer_blocks', type=int, default=None)
    parser.add_argument('--num_heads', type=int, default=None)
    parser.add_argument('--seq_encoder_type', type=str, default=None,
                        choices=['swiglu', 'transformer', 'longer'])
    parser.add_argument('--hidden_mult', type=int, default=None)
    parser.add_argument('--dropout_rate', type=float, default=None)
    parser.add_argument('--seq_top_k', type=int, default=None)
    parser.add_argument('--action_num', type=int, default=None)
    parser.add_argument('--rank_mixer_mode', type=str, default=None,
                        choices=['full', 'ffn_only', 'none'])
    parser.add_argument('--rope_base', type=float, default=None)
    parser.add_argument('--emb_skip_threshold', type=int, default=None)
    parser.add_argument('--seq_id_threshold', type=int, default=None)
    parser.add_argument('--ns_tokenizer_type', type=str, default=None,
                        choices=['group', 'rankmixer'])
    parser.add_argument('--user_ns_tokens', type=int, default=None)
    parser.add_argument('--item_ns_tokens', type=int, default=None)
    parser.add_argument('--use_rope', action='store_true', default=None)
    parser.add_argument('--no_time_buckets', dest='use_time_buckets', action='store_false', default=None)
    parser.add_argument('--use_time_buckets', dest='use_time_buckets', action='store_true', default=None)
    parser.add_argument('--seq_causal', action='store_true', default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.data_dir:
        raise ValueError(
            "data_dir is required; set one of EVAL_DATA_PATH, TEST_DATA_PATH, "
            "PREDICT_DATA_PATH, INFER_DATA_PATH, TRAIN_DATA_PATH, or --data_dir"
        )
    if not args.ckpt_path:
        raise ValueError(
            "ckpt_path is required; set one of MODEL_OUTPUT_PATH, PREDICT_MODEL_PATH, "
            "MODEL_PATH, CKPT_PATH, TRAIN_CKPT_PATH, or --ckpt_path"
        )

    os.makedirs(args.log_dir, exist_ok=True)
    create_logger(os.path.join(args.log_dir, 'infer.log'))
    set_seed(args.seed)

    model_path = find_latest_model_path(args.ckpt_path)
    ckpt_dir = resolve_checkpoint_dir(model_path)

    train_config = load_train_config(ckpt_dir)
    schema_path = resolve_schema_path(args, ckpt_dir)
    seq_max_lens_raw = args.seq_max_lens or train_config.get('seq_max_lens')
    seq_max_lens = parse_seq_max_lens(seq_max_lens_raw)
    batch_size = args.batch_size or int(train_config.get('batch_size', 256))
    num_workers = (
        args.num_workers
        if args.num_workers is not None
        else int(train_config.get('num_workers', 16))
    )

    logging.info("Args: %s", vars(args))
    logging.info("Using ckpt_dir=%s model_path=%s", ckpt_dir, model_path)
    logging.info("Using data_dir=%s schema_path=%s", args.data_dir, schema_path)
    logging.info("seq_max_lens=%s batch_size=%s num_workers=%s", seq_max_lens, batch_size, num_workers)

    dataset = PCVRParquetDataset(
        parquet_path=args.data_dir,
        schema_path=schema_path,
        batch_size=batch_size,
        seq_max_lens=seq_max_lens,
        shuffle=False,
        buffer_batches=0,
        clip_vocab=True,
        is_training=False,
    )
    loader_kw: Dict[str, Any] = {}
    if num_workers > 0:
        loader_kw['persistent_workers'] = True
        loader_kw['prefetch_factor'] = 2
    loader = DataLoader(
        dataset,
        batch_size=None,
        num_workers=num_workers,
        pin_memory=args.device.startswith('cuda'),
        **loader_kw,
    )

    ns_groups_path = resolve_ns_groups_path(train_config, ckpt_dir, args.ns_groups_json)
    model = build_model(dataset, train_config, ns_groups_path, args)
    state = torch.load(model_path, map_location='cpu')
    model.load_state_dict(state)
    model.to(args.device)
    model.eval()

    if args.compile:
        logging.info("Compiling model with torch.compile")
        model = torch.compile(model)  # type: ignore[assignment]

    writer = PredictionWriter(args.output_path)
    total_rows = 0
    scored_batches = 0
    latencies: List[float] = []
    start_all = time.perf_counter()
    try:
        for user_ids, item_ids, preds, batch_rows, latency_ms in iter_predictions(
            model=model,
            loader=loader,
            device=args.device,
            amp_dtype=args.amp_dtype,
            warmup_batches=args.warmup_batches,
            max_batches=args.max_batches,
        ):
            writer.write_batch(user_ids, item_ids, preds)
            total_rows += batch_rows
            scored_batches += 1
            if latency_ms is not None:
                latencies.append(latency_ms)
            if scored_batches % 100 == 0:
                logging.info(
                    "scored_batches=%s rows=%s last_model_latency_ms=%.3f",
                    scored_batches, total_rows, latency_ms if latency_ms is not None else -1.0,
                )
    finally:
        writer.close()

    elapsed = time.perf_counter() - start_all
    if latencies:
        lat = torch.tensor(latencies)
        logging.info(
            "Inference done: rows=%s batches=%s output=%s elapsed_sec=%.3f rows_per_sec=%.2f "
            "model_latency_ms mean=%.3f p50=%.3f p95=%.3f max=%.3f",
            total_rows,
            scored_batches,
            args.output_path,
            elapsed,
            total_rows / max(elapsed, 1e-9),
            float(lat.mean()),
            float(lat.quantile(0.50)),
            float(lat.quantile(0.95)),
            float(lat.max()),
        )
    else:
        logging.info("Inference finished with no scored batches; warmup_batches may exceed data size.")


if __name__ == "__main__":
    main()
