#!/usr/bin/env python3
"""Offline sequence truncation ablation for the validation tail."""

import argparse
import glob
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dataset import PCVRParquetDataset  # noqa: E402
from infer import (  # noqa: E402
    _FALLBACK_BATCH_SIZE,
    _FALLBACK_SEQ_MAX_LENS,
    _batch_to_model_input,
    _parse_seq_max_lens,
    build_model,
    load_model_state_strict,
    load_train_config,
    resolve_model_cfg,
)


DEFAULT_GRIDS = {
    "seq_a": [64, 128, 256, 384, 512],
    "seq_b": [64, 128, 256, 384, 512],
    "seq_c": [128, 256, 512, 768, 1024],
    "seq_d": [128, 256, 512, 768, 1024],
}


@dataclass
class Metrics:
    auc: float
    logloss: float
    rows: int


@dataclass
class CandidateResult:
    domain: str
    length: int
    auc: float
    logloss: float
    auc_delta: float
    logloss_delta: float
    cdf: float = 0.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run validation-tail seq_max_lens ablations and print a CDF-based recommendation."
    )
    parser.add_argument("--model_dir", type=str, default=os.environ.get("MODEL_OUTPUT_PATH"))
    parser.add_argument("--data_dir", type=str, default=os.environ.get("TRAIN_DATA_PATH"))
    parser.add_argument("--schema_path", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch_size", type=int, default=0)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--valid_ratio", type=float, default=0.0)
    parser.add_argument("--max_batches", type=int, default=0)
    return parser.parse_args()


def resolve_schema_path(model_dir: str, data_dir: str, schema_path: Optional[str]) -> str:
    if schema_path:
        return schema_path
    model_schema = os.path.join(model_dir, "schema.json")
    if os.path.exists(model_schema):
        return model_schema
    return os.path.join(data_dir, "schema.json")


def resolve_model_dir(model_dir: Optional[str]) -> str:
    if model_dir:
        return model_dir

    ckpt_root = os.environ.get("TRAIN_CKPT_PATH")
    if not ckpt_root:
        raise ValueError("Set MODEL_OUTPUT_PATH, pass --model_dir, or set TRAIN_CKPT_PATH")

    best_dirs = glob.glob(os.path.join(ckpt_root, "*.best_model"))
    if not best_dirs:
        raise FileNotFoundError(f"No *.best_model directory found under TRAIN_CKPT_PATH={ckpt_root!r}")
    return max(best_dirs, key=os.path.getmtime)


def find_ckpt_path(model_dir: str) -> str:
    candidates = sorted(glob.glob(os.path.join(model_dir, "*.pt")))
    if not candidates:
        raise FileNotFoundError(f"No *.pt checkpoint found under {model_dir!r}")
    return candidates[0]


def validation_row_group_range(data_dir: str, valid_ratio: float) -> tuple:
    parquet_files = sorted(glob.glob(os.path.join(data_dir, "*.parquet")))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found under {data_dir!r}")

    total_rgs = 0
    for file_path in parquet_files:
        total_rgs += pq.ParquetFile(file_path).metadata.num_row_groups

    n_valid_rgs = max(1, int(total_rgs * valid_ratio))
    return total_rgs - n_valid_rgs, total_rgs


def make_valid_loader(
    data_dir: str,
    schema_path: str,
    batch_size: int,
    seq_max_lens: Dict[str, int],
    valid_ratio: float,
    num_workers: int,
    drop_high_missing_scalar_ints: bool,
    use_hashed_item_id: bool,
    item_id_hash_buckets: int,
) -> DataLoader:
    row_group_range = validation_row_group_range(data_dir, valid_ratio)
    dataset = PCVRParquetDataset(
        parquet_path=data_dir,
        schema_path=schema_path,
        batch_size=batch_size,
        seq_max_lens=seq_max_lens,
        shuffle=False,
        buffer_batches=0,
        row_group_range=row_group_range,
        is_training=True,
        drop_high_missing_scalar_ints=drop_high_missing_scalar_ints,
        use_hashed_item_id=use_hashed_item_id,
        item_id_hash_buckets=item_id_hash_buckets,
    )
    kwargs = {}
    if num_workers > 0:
        kwargs["prefetch_factor"] = 2
    return DataLoader(
        dataset,
        batch_size=None,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        **kwargs,
    )


def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: str,
    max_batches: int,
) -> Metrics:
    logits_list = []
    labels_list = []

    model.eval()
    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            if max_batches and batch_idx >= max_batches:
                break
            model_input = _batch_to_model_input(batch, device)
            logits, _ = model.predict(model_input)
            logits_list.append(logits.squeeze(-1).detach().cpu())
            labels_list.append(batch["label"].detach().cpu().long())

    if not logits_list:
        raise RuntimeError("No validation batches were evaluated")

    logits = torch.cat(logits_list, dim=0)
    labels = torch.cat(labels_list, dim=0)

    valid_mask = ~torch.isnan(logits)
    logits = logits[valid_mask]
    labels = labels[valid_mask]
    probs = torch.sigmoid(logits).numpy()
    labels_np = labels.numpy()

    if len(np.unique(labels_np)) < 2:
        auc = 0.0
    else:
        auc = binary_auc(labels_np, probs)
    logloss = float(F.binary_cross_entropy_with_logits(logits, labels.float()).item())
    return Metrics(auc=auc, logloss=logloss, rows=int(labels.numel()))


def binary_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(scores)
    sorted_scores = scores[order]
    ranks_sorted = np.arange(1, len(scores) + 1, dtype=np.float64)

    start = 0
    while start < len(scores):
        end = start + 1
        while end < len(scores) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        if end - start > 1:
            ranks_sorted[start:end] = ranks_sorted[start:end].mean()
        start = end

    ranks = np.empty_like(ranks_sorted)
    ranks[order] = ranks_sorted

    pos = labels == 1
    n_pos = int(pos.sum())
    n_neg = int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.0
    rank_sum_pos = float(ranks[pos].sum())
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def candidate_lengths(domain: str, baseline_len: int) -> List[int]:
    grid = list(DEFAULT_GRIDS.get(domain, [baseline_len]))
    if baseline_len not in grid:
        grid.append(baseline_len)
    return sorted(set(grid))


def with_candidate_length(
    baseline: Dict[str, int],
    domain: str,
    length: int,
) -> Dict[str, int]:
    seq_max_lens = dict(baseline)
    seq_max_lens[domain] = length
    return seq_max_lens


def add_domain_cdf(results: List[CandidateResult]) -> None:
    improvements = [max(0.0, r.logloss_delta) for r in results]
    total = sum(improvements)
    cumulative = 0.0
    for result, improvement in zip(results, improvements):
        cumulative += improvement
        result.cdf = cumulative / total if total > 0 else 0.0


def select_domain_candidate(results: List[CandidateResult]) -> CandidateResult:
    best_auc = max(r.auc for r in results)
    near_best = [r for r in results if best_auc - r.auc <= 0.0001]
    cdf_ready = [r for r in near_best if r.cdf >= 0.95]
    if cdf_ready:
        return min(cdf_ready, key=lambda r: r.length)
    return min(near_best, key=lambda r: r.length)


def choose_recommendation(
    domain_selections: Iterable[CandidateResult],
) -> Optional[CandidateResult]:
    positive = [r for r in domain_selections if r.auc_delta > 0]
    if not positive:
        return None
    best_delta = max(r.auc_delta for r in positive)
    near_best = [r for r in positive if best_delta - r.auc_delta <= 0.0001]
    return min(near_best, key=lambda r: r.length)


def format_seq_max_lens(seq_max_lens: Dict[str, int]) -> str:
    domains = [d for d in ["seq_a", "seq_b", "seq_c", "seq_d"] if d in seq_max_lens]
    domains.extend(sorted(d for d in seq_max_lens if d not in domains))
    return ",".join(f"{domain}:{seq_max_lens[domain]}" for domain in domains)


def print_results(
    baseline: Dict[str, int],
    baseline_metrics: Metrics,
    by_domain: Dict[str, List[CandidateResult]],
    recommendation: Optional[CandidateResult],
) -> None:
    print("\nBaseline")
    print(f"seq_max_lens: {format_seq_max_lens(baseline)}")
    print(
        f"valid_auc={baseline_metrics.auc:.6f} "
        f"valid_logloss={baseline_metrics.logloss:.6f} "
        f"rows={baseline_metrics.rows}"
    )

    for domain, results in by_domain.items():
        print(f"\n[{domain}]")
        print("length\tauc\tauc_delta\tlogloss\tlogloss_delta\tcdf")
        for r in results:
            print(
                f"{r.length}\t{r.auc:.6f}\t{r.auc_delta:+.6f}\t"
                f"{r.logloss:.6f}\t{r.logloss_delta:+.6f}\t{r.cdf:.3f}"
            )

    print("\nRecommendation")
    if recommendation is None:
        print("No seq_max_lens change is recommended: all candidates have auc_delta <= 0.")
        return

    next_lens = with_candidate_length(baseline, recommendation.domain, recommendation.length)
    print(
        f"Change only {recommendation.domain} to {recommendation.length} "
        f"(auc_delta={recommendation.auc_delta:+.6f}, "
        f"logloss_delta={recommendation.logloss_delta:+.6f})."
    )
    print("Next run.sh candidate:")
    print(f"    --seq_max_lens {format_seq_max_lens(next_lens)} \\")


def main() -> None:
    args = parse_args()
    model_dir = resolve_model_dir(args.model_dir)
    if not args.data_dir:
        raise ValueError("Set TRAIN_DATA_PATH or pass --data_dir")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    logging.info("model_dir: %s", model_dir)
    train_config = load_train_config(model_dir)
    schema_path = resolve_schema_path(model_dir, args.data_dir, args.schema_path)
    seq_max_lens = _parse_seq_max_lens(train_config.get("seq_max_lens", _FALLBACK_SEQ_MAX_LENS))
    valid_ratio = args.valid_ratio or float(train_config.get("valid_ratio", 0.1))
    batch_size = args.batch_size or int(train_config.get("batch_size", _FALLBACK_BATCH_SIZE))
    drop_high_missing_scalar_ints = bool(train_config.get("drop_high_missing_scalar_ints", False))
    use_hashed_item_id = bool(train_config.get("use_hashed_item_id", False))
    item_id_hash_buckets = int(train_config.get("item_id_hash_buckets", 524288))

    logging.info("schema_path: %s", schema_path)
    logging.info("baseline seq_max_lens: %s", format_seq_max_lens(seq_max_lens))
    logging.info("valid_ratio: %s, batch_size: %s", valid_ratio, batch_size)

    model_dataset = PCVRParquetDataset(
        parquet_path=args.data_dir,
        schema_path=schema_path,
        batch_size=batch_size,
        seq_max_lens=seq_max_lens,
        shuffle=False,
        buffer_batches=0,
        row_group_range=validation_row_group_range(args.data_dir, valid_ratio),
        is_training=True,
        drop_high_missing_scalar_ints=drop_high_missing_scalar_ints,
        use_hashed_item_id=use_hashed_item_id,
        item_id_hash_buckets=item_id_hash_buckets,
    )
    model_cfg = resolve_model_cfg(train_config)
    ns_groups_json = train_config.get("ns_groups_json")
    if ns_groups_json:
        local_candidate = os.path.join(model_dir, os.path.basename(ns_groups_json))
        if os.path.exists(local_candidate):
            ns_groups_json = local_candidate

    model = build_model(
        model_dataset,
        model_cfg=model_cfg,
        ns_groups_json=ns_groups_json,
        device=args.device,
    )
    load_model_state_strict(model, find_ckpt_path(model_dir), args.device)

    base_loader = make_valid_loader(
        args.data_dir, schema_path, batch_size, seq_max_lens, valid_ratio,
        args.num_workers, drop_high_missing_scalar_ints,
        use_hashed_item_id, item_id_hash_buckets)
    baseline_metrics = evaluate(model, base_loader, args.device, args.max_batches)

    by_domain: Dict[str, List[CandidateResult]] = {}
    domain_selections: List[CandidateResult] = []
    for domain in ["seq_a", "seq_b", "seq_c", "seq_d"]:
        if domain not in seq_max_lens:
            continue
        results = []
        for length in candidate_lengths(domain, seq_max_lens[domain]):
            if length == seq_max_lens[domain]:
                metrics = baseline_metrics
            else:
                loader = make_valid_loader(
                    args.data_dir,
                    schema_path,
                    batch_size,
                    with_candidate_length(seq_max_lens, domain, length),
                    valid_ratio,
                    args.num_workers,
                    drop_high_missing_scalar_ints,
                    use_hashed_item_id,
                    item_id_hash_buckets,
                )
                metrics = evaluate(model, loader, args.device, args.max_batches)
            results.append(CandidateResult(
                domain=domain,
                length=length,
                auc=metrics.auc,
                logloss=metrics.logloss,
                auc_delta=metrics.auc - baseline_metrics.auc,
                logloss_delta=baseline_metrics.logloss - metrics.logloss,
            ))
        results.sort(key=lambda r: r.length)
        add_domain_cdf(results)
        by_domain[domain] = results
        domain_selections.append(select_domain_candidate(results))

    recommendation = choose_recommendation(domain_selections)
    print_results(seq_max_lens, baseline_metrics, by_domain, recommendation)


if __name__ == "__main__":
    main()
