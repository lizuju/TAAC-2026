"""PCVRHyFormer pointwise trainer (binary-classification, AUC-monitored).

Despite the historical "Ranking" suffix in the class name, the training loop
uses pointwise BCE / Focal loss and evaluates Binary AUC + binary logloss.
"""

import os
import glob
import shutil
import logging
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score

from utils import sigmoid_focal_loss, EarlyStopping, EMA, SWA
from model import ModelInput


class PCVRHyFormerRankingTrainer:
    """PCVRHyFormer trainer for pointwise binary classification.

    Uses PCVR data layout:
    - user_int_feats, user_dense_feats
    - item_int_feats, item_dense_feats
    - seq_a, seq_b, seq_c, seq_d (each with *_len companion)
    - label (binary)

    Loss: BCEWithLogitsLoss or Focal Loss.
    Metrics: BinaryAUROC + binary logloss.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        valid_loader: DataLoader,
        lr: float,
        num_epochs: int,
        device: str,
        save_dir: str,
        early_stopping: EarlyStopping,
        loss_type: str = 'bce',
        focal_alpha: float = 0.1,
        focal_gamma: float = 2.0,
        lr_scheduler: str = 'none',
        lr_warmup_ratio: float = 0.0,
        sparse_lr: float = 0.05,
        sparse_weight_decay: float = 0.0,
        reinit_sparse_after_epoch: int = 1,
        reinit_cardinality_threshold: int = 0,
        ckpt_params: Optional[Dict[str, Any]] = None,
        writer: Optional[Any] = None,
        schema_path: Optional[str] = None,
        ns_groups_path: Optional[str] = None,
        eval_every_n_steps: int = 0,
        log_every_n_steps: int = 200,
        train_config: Optional[Dict[str, Any]] = None,
        use_amp: bool = False,
        amp_dtype: str = 'bf16',
        use_compile: bool = False,
        compile_mode: str = 'default',
        # S1: pairwise ranking auxiliary loss
        use_pairwise_ranking_loss: bool = False,
        pairwise_ranking_weight: float = 0.1,
        pairwise_ranking_margin: float = 1.0,
        pairwise_ranking_num_pairs: int = 0,
        # S2: per-loop process supervision weight on auxiliary logits
        loop_aux_loss_weight: float = 0.3,
        # S3: weight averaging (EMA + SWA). Both produce a single output
        # checkpoint and are therefore competition-compliant.
        use_ema: bool = False,
        ema_decay: float = 0.999,
        ema_start_step: int = 0,
        use_swa: bool = False,
        swa_start_step: int = 0,
        swa_freq: int = 100,
    ) -> None:
        self.model: nn.Module = model
        self.forward_model: nn.Module = model
        self.train_loader: DataLoader = train_loader
        self.valid_loader: DataLoader = valid_loader
        self.writer = writer
        # schema_path is copied alongside every checkpoint so that infer.py can
        # rebuild the exact same feature schema the model was trained with.
        self.schema_path: Optional[str] = schema_path
        # ns_groups_path is optional; copied next to schema.json when provided
        # and points at an existing file. Keeping the JSON inside the ckpt dir
        # makes the checkpoint self-contained for evaluation environments that
        # do not ship ns_groups.json separately.
        self.ns_groups_path: Optional[str] = ns_groups_path

        # Dual optimizer: Adagrad for sparse Embeddings, AdamW for dense params.
        self.sparse_optimizer: Optional[torch.optim.Optimizer]
        if hasattr(model, 'get_sparse_params'):
            sparse_params = model.get_sparse_params()
            dense_params = model.get_dense_params()
            sparse_param_count = sum(p.numel() for p in sparse_params)
            dense_param_count = sum(p.numel() for p in dense_params)
            logging.info(f"Sparse params: {len(sparse_params)} tensors, {sparse_param_count:,} parameters (Adagrad lr={sparse_lr})")
            logging.info(f"Dense params: {len(dense_params)} tensors, {dense_param_count:,} parameters (AdamW lr={lr})")
            self.sparse_optimizer = torch.optim.Adagrad(
                sparse_params, lr=sparse_lr, weight_decay=sparse_weight_decay
            )
            self.dense_optimizer: torch.optim.Optimizer = torch.optim.AdamW(
                dense_params, lr=lr, betas=(0.9, 0.98)
            )
        else:
            self.sparse_optimizer = None
            self.dense_optimizer = torch.optim.AdamW(
                model.parameters(), lr=lr, betas=(0.9, 0.98)
            )

        self.num_epochs: int = num_epochs
        self.device: str = device
        self.save_dir: str = save_dir
        self.early_stopping: EarlyStopping = early_stopping
        self.loss_type: str = loss_type
        self.focal_alpha: float = focal_alpha
        self.focal_gamma: float = focal_gamma
        self.lr_scheduler: str = lr_scheduler
        self.lr_warmup_ratio: float = lr_warmup_ratio
        self.reinit_sparse_after_epoch: int = reinit_sparse_after_epoch
        self.reinit_cardinality_threshold: int = reinit_cardinality_threshold
        self.sparse_lr: float = sparse_lr
        self.sparse_weight_decay: float = sparse_weight_decay
        self.ckpt_params: Dict[str, Any] = ckpt_params or {}
        self.eval_every_n_steps: int = eval_every_n_steps
        self.log_every_n_steps: int = max(0, int(log_every_n_steps))
        self.train_config: Optional[Dict[str, Any]] = train_config
        self._last_train_auc_recent: Optional[float] = None
        self._last_train_loss_recent: Optional[float] = None
        self._last_eval_stats: Dict[str, float] = {}
        self.use_amp = bool(use_amp and str(device).startswith('cuda') and torch.cuda.is_available())
        self.amp_dtype = torch.bfloat16 if amp_dtype == 'bf16' else torch.float16
        self.use_amp_scaler = bool(self.use_amp and amp_dtype == 'fp16')
        self.grad_scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp_scaler)
        self.use_compile = bool(use_compile)
        self.compile_mode = compile_mode
        if self.use_compile:
            if hasattr(torch, 'compile'):
                mode = None if compile_mode == 'default' else compile_mode
                self.forward_model = torch.compile(self.model, mode=mode)
                logging.info(f"torch.compile enabled for training forward, mode={compile_mode}")
            else:
                self.use_compile = False
                logging.warning("torch.compile requested but unavailable; continuing without compile")
        if self.use_amp:
            logging.info(
                f"AMP enabled for training: dtype={amp_dtype}, "
                f"grad_scaler={self.use_amp_scaler}")
        elif use_amp:
            logging.warning("AMP requested but CUDA is unavailable or device is not cuda; disabled")
        self._dense_base_lrs = [group['lr'] for group in self.dense_optimizer.param_groups]
        self._dense_lr_step = 0
        self._dense_lr_total_steps = 0
        self._dense_lr_warmup_steps = 0
        if self.lr_scheduler == 'cosine':
            schedule_epochs = min(self.num_epochs, max(1, self.early_stopping.patience * 2 + 2))
            self._dense_lr_total_steps = max(1, len(self.train_loader) * schedule_epochs)
            self._dense_lr_warmup_steps = int(self._dense_lr_total_steps * self.lr_warmup_ratio)
            self._apply_dense_lr_scale(self._dense_lr_scale(0))
            logging.info(
                f"Dense lr scheduler=cosine, total_steps={self._dense_lr_total_steps}, "
                f"warmup_steps={self._dense_lr_warmup_steps}, schedule_epochs={schedule_epochs}"
            )

        # Auxiliary losses.
        self.use_pairwise_ranking_loss: bool = bool(use_pairwise_ranking_loss)
        self.pairwise_ranking_weight: float = float(pairwise_ranking_weight)
        self.pairwise_ranking_margin: float = float(pairwise_ranking_margin)
        # ``num_pairs <= 0`` -> dynamically use min(num_pos, num_neg) per batch.
        self.pairwise_ranking_num_pairs: int = int(pairwise_ranking_num_pairs)
        self.loop_aux_loss_weight: float = float(loop_aux_loss_weight)
        # ``forward_train`` is added by PCVRHyFormer; trainer uses it when
        # available to also receive per-loop auxiliary logits.
        self._has_forward_train: bool = hasattr(model, 'forward_train')

        logging.info(f"PCVRHyFormerRankingTrainer loss_type={loss_type}, "
                     f"focal_alpha={focal_alpha}, focal_gamma={focal_gamma}, "
                     f"reinit_sparse_after_epoch={reinit_sparse_after_epoch}")
        logging.info(
            f"Aux losses: pairwise_ranking={self.use_pairwise_ranking_loss} "
            f"(w={self.pairwise_ranking_weight}, margin={self.pairwise_ranking_margin}, "
            f"num_pairs={self.pairwise_ranking_num_pairs}), "
            f"loop_aux_loss_weight={self.loop_aux_loss_weight}"
        )

        # ---- Weight averaging (EMA / SWA) ----
        # EMA: maintained online every step; valid runs against EMA weights and
        # ``EarlyStopping`` automatically persists the EMA snapshot, so the
        # final checkpoint on disk is already an EMA checkpoint (compliant).
        # SWA: accumulated only after ``swa_start_step`` to avoid polluting
        # the average with early-training noise. Compared against the EMA/best
        # checkpoint at the end of training; winner overwrites the on-disk best.
        self.use_ema: bool = bool(use_ema)
        self.ema_decay: float = float(ema_decay)
        # EMA is created lazily in _train_step on the first step at or after
        # ema_start_step. Shadow is seeded from the model at that moment, so
        # random-init weights never contaminate the average.
        self._ema_start_step: int = max(0, int(ema_start_step))
        self.ema: Optional[EMA] = None
        self._ema_initialized: bool = False
        self.use_swa: bool = bool(use_swa)
        self.swa_start_step: int = int(swa_start_step)
        self.swa_freq: int = max(1, int(swa_freq))
        self.swa: Optional[SWA] = SWA(model) if self.use_swa else None
        logging.info(
            f"Weight averaging: ema={self.use_ema} (decay={self.ema_decay}), "
            f"swa={self.use_swa} (start_step={self.swa_start_step}, freq={self.swa_freq})"
        )
        logging.info(f"Training diagnostics: log_every_n_steps={self.log_every_n_steps}")

        # Diagnostic state: per-epoch summary + sparse emb leaderboard.
        self._last_sparse_norm_top5: List[Tuple[str, float]] = []
        self._epoch_history: List[Dict[str, Any]] = []
        self._epoch_start_step: int = 0
        self._epoch_start_time: float = 0.0

        # Pre-training summary: parameter / dataset breakdown for quick eyeballing.
        self._log_pretraining_summary()

    def _log_pretraining_summary(self) -> None:
        """One-shot summary printed right after trainer init.

        Sparse vs dense parameter counts; embedding tables; loader sizes;
        rough initial sparse embedding norm so later epochs can be compared.
        """
        try:
            sparse_params = self.model.get_sparse_params()
            dense_params = self.model.get_dense_params()
        except Exception:  # noqa: BLE001
            sparse_params, dense_params = [], list(self.model.parameters())

        sparse_param_count = sum(p.numel() for p in sparse_params)
        dense_param_count = sum(p.numel() for p in dense_params)
        total = sparse_param_count + dense_param_count
        sparse_ratio = sparse_param_count / max(total, 1) * 100.0

        emb_count = 0
        emb_rows = 0
        init_norms: List[float] = []
        for module in self.model.modules():
            if isinstance(module, nn.Embedding):
                emb_count += 1
                emb_rows += module.num_embeddings
                w = module.weight.detach().float()
                init_norms.append(float(w.norm(dim=1).mean().cpu().item()))

        try:
            train_batches = len(self.train_loader)
            valid_batches = len(self.valid_loader)
        except Exception:  # noqa: BLE001
            train_batches, valid_batches = -1, -1

        logging.info(
            "=" * 30 + " Pre-Training Summary " + "=" * 30
        )
        logging.info(
            f"Params total={total:,}, sparse={sparse_param_count:,} ({sparse_ratio:.1f}%), "
            f"dense={dense_param_count:,}"
        )
        logging.info(
            f"Embedding tables={emb_count}, total rows={emb_rows:,}, "
            f"init mean row-norm avg={float(np.mean(init_norms)) if init_norms else 0.0:.4f}, "
            f"max={float(np.max(init_norms)) if init_norms else 0.0:.4f}"
        )
        logging.info(
            f"Train batches/epoch={train_batches}, valid batches={valid_batches}"
        )
        logging.info(
            f"Regularization | sparse_weight_decay={self.sparse_weight_decay}, "
            f"focal_alpha={self.focal_alpha}, focal_gamma={self.focal_gamma}"
        )
        logging.info("=" * 80)

    def _log_epoch_summary_table(self) -> None:
        """Print every epoch's valid AUC / loss / gap as a final table.

        Distribution-shift signature: train_recent steadily up while valid
        plateaus or drops; train_valid_gap goes from negative -> positive.
        """
        if not self._epoch_history:
            return
        logging.info("=" * 30 + " Per-Epoch Summary " + "=" * 30)
        header = (
            f"{'epoch':>5} | {'step':>6} | {'val_auc':>9} | {'val_loss':>9} | "
            f"{'train_recent':>13} | {'gap':>8} | "
            f"{'pos_prob':>9} | {'neg_prob':>9} | "
            f"{'emb_mean':>9} | {'emb_max':>9} | "
            f"{'sec':>5}"
        )
        logging.info(header)
        logging.info("-" * len(header))
        for entry in self._epoch_history:
            row = (
                f"{entry['epoch']:>5d} | "
                f"{entry['step']:>6d} | "
                f"{entry['val_auc']:>9.6f} | "
                f"{entry['val_loss']:>9.6f} | "
                f"{entry.get('train_recent', float('nan')):>13.6f} | "
                f"{entry.get('gap', float('nan')):>+8.5f} | "
                f"{entry.get('pos_prob', 0.0):>9.4f} | "
                f"{entry.get('neg_prob', 0.0):>9.4f} | "
                f"{entry.get('emb_mean', float('nan')):>9.4f} | "
                f"{entry.get('emb_max', float('nan')):>9.4f} | "
                f"{entry.get('duration_sec', 0.0):>5.0f}"
            )
            logging.info(row)
        logging.info("=" * 80)

    def _autocast_context(self):
        return torch.autocast(
            device_type='cuda',
            dtype=self.amp_dtype,
            enabled=self.use_amp,
        )

    def _dense_lr_scale(self, step: int) -> float:
        if self.lr_scheduler != 'cosine':
            return 1.0
        if self._dense_lr_warmup_steps > 0 and step < self._dense_lr_warmup_steps:
            return max(float(step + 1) / float(self._dense_lr_warmup_steps), 1e-8)
        decay_steps = max(1, self._dense_lr_total_steps - self._dense_lr_warmup_steps)
        progress = min(1.0, max(0.0, float(step - self._dense_lr_warmup_steps) / float(decay_steps)))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    def _apply_dense_lr_scale(self, scale: float) -> None:
        for group, base_lr in zip(self.dense_optimizer.param_groups, self._dense_base_lrs):
            group['lr'] = base_lr * scale

    def _step_dense_lr_scheduler(self) -> None:
        if self.lr_scheduler != 'cosine':
            return
        self._dense_lr_step += 1
        self._apply_dense_lr_scale(self._dense_lr_scale(self._dense_lr_step))

    @staticmethod
    def _optimizer_grad_norm(optimizer: Optional[torch.optim.Optimizer]) -> float:
        if optimizer is None:
            return 0.0
        total_sq = 0.0
        for group in optimizer.param_groups:
            for param in group['params']:
                grad = param.grad
                if grad is None:
                    continue
                if grad.is_sparse:
                    values = grad.coalesce().values().detach().float()
                    norm = values.norm(2).item()
                else:
                    norm = grad.detach().float().norm(2).item()
                total_sq += norm * norm
        return math.sqrt(total_sq)

    @staticmethod
    def _first_lr(optimizer: Optional[torch.optim.Optimizer]) -> float:
        if optimizer is None or not optimizer.param_groups:
            return 0.0
        return float(optimizer.param_groups[0].get('lr', 0.0))

    @staticmethod
    def _summarize_predictions(
        logits: torch.Tensor,
        labels: torch.Tensor,
    ) -> Dict[str, float]:
        probs = torch.sigmoid(logits.detach().float()).cpu().numpy()
        labels_np = labels.detach().long().cpu().numpy()
        nan_mask = np.isnan(probs)
        if nan_mask.any():
            probs = probs[~nan_mask]
            labels_np = labels_np[~nan_mask]
        if len(probs) == 0:
            return {
                'n': 0.0, 'auc': 0.0, 'label_rate': 0.0,
                'prob_mean': 0.0, 'prob_std': 0.0,
                'prob_p01': 0.0, 'prob_p50': 0.0, 'prob_p99': 0.0,
                'pos_prob_mean': 0.0, 'neg_prob_mean': 0.0,
            }
        if len(np.unique(labels_np)) < 2:
            auc = 0.0
        else:
            auc = float(roc_auc_score(labels_np, probs))
        pos_mask = labels_np == 1
        neg_mask = labels_np == 0
        return {
            'n': float(len(probs)),
            'auc': auc,
            'label_rate': float(labels_np.mean()),
            'prob_mean': float(probs.mean()),
            'prob_std': float(probs.std()),
            'prob_p01': float(np.percentile(probs, 1)),
            'prob_p50': float(np.percentile(probs, 50)),
            'prob_p99': float(np.percentile(probs, 99)),
            'pos_prob_mean': float(probs[pos_mask].mean()) if pos_mask.any() else 0.0,
            'neg_prob_mean': float(probs[neg_mask].mean()) if neg_mask.any() else 0.0,
        }

    @staticmethod
    def _tensor_scalar(value: Any) -> Optional[float]:
        if isinstance(value, torch.Tensor):
            if value.numel() == 1:
                return float(value.detach().cpu().item())
            return float(value.detach().float().norm().cpu().item())
        return None

    def _collect_model_diagnostics(self) -> Dict[str, float]:
        diagnostics: Dict[str, float] = {}
        model = self.model
        for name in [
            'seq_time_feat_scale',
            'seq_recency_gate_scale',
            'final_ns_scale',
            'target_din_scale',
        ]:
            if hasattr(model, name):
                value = self._tensor_scalar(getattr(model, name))
                if value is not None:
                    diagnostics[name] = value
        if hasattr(model, 'attr_hit_proj'):
            diagnostics['attr_hit_proj_w_norm'] = float(
                model.attr_hit_proj.weight.detach().float().norm().cpu().item())
        if hasattr(model, 'ue_pair_fusion') and not getattr(model.ue_pair_fusion, 'is_noop', True):
            out_proj = getattr(model.ue_pair_fusion, 'out_proj', None)
            if out_proj is not None and hasattr(out_proj[0], 'weight'):
                diagnostics['ue_pair_out_w_norm'] = float(
                    out_proj[0].weight.detach().float().norm().cpu().item())

        # Sparse embedding norm summary: across all nn.Embedding weights,
        # compute per-table mean L2 norm (over rows) and identify the tables
        # whose mean row-norm is largest. Distribution-shift overfitting
        # shows up here as a small number of tables with huge mean norm.
        sparse_norms: List[Tuple[str, float]] = []
        for module_name, module in model.named_modules():
            if isinstance(module, nn.Embedding) and module.weight.requires_grad:
                weight = module.weight.detach().float()
                # Mean of per-row L2 norms; ignore padding_idx=0 if present.
                if module.padding_idx is not None and module.num_embeddings > 1:
                    rows = torch.cat([weight[:module.padding_idx],
                                      weight[module.padding_idx + 1:]], dim=0)
                else:
                    rows = weight
                if rows.numel() == 0:
                    continue
                mean_norm = float(rows.norm(dim=1).mean().cpu().item())
                sparse_norms.append((module_name, mean_norm))

        if sparse_norms:
            norms_only = [n for _, n in sparse_norms]
            diagnostics['sparse_emb_mean_norm'] = float(np.mean(norms_only))
            diagnostics['sparse_emb_max_norm'] = float(np.max(norms_only))
            diagnostics['sparse_emb_min_norm'] = float(np.min(norms_only))
            diagnostics['sparse_emb_p90_norm'] = float(np.percentile(norms_only, 90))
            diagnostics['sparse_emb_p99_norm'] = float(np.percentile(norms_only, 99))
            diagnostics['sparse_emb_n_tables'] = float(len(sparse_norms))
            self._last_sparse_norm_top5 = sorted(
                sparse_norms, key=lambda x: x[1], reverse=True
            )[:5]
        return diagnostics

    def _build_step_dir_name(self, global_step: int, is_best: bool = False) -> str:
        """Build a checkpoint sub-directory name such as
        ``global_step2500.layer=2.head=4.hidden=64[.best_model]``.
        """
        parts = [f"global_step{global_step}"]
        for key in ("layer", "head", "hidden"):
            if key in self.ckpt_params:
                parts.append(f"{key}={self.ckpt_params[key]}")
        name = ".".join(parts)
        if is_best:
            name += ".best_model"
        return name

    def _write_sidecar_files(self, ckpt_dir: str) -> None:
        """Write sidecar files next to a ``model.pt``.

        Currently persists up to three files, all overwritten on every call:

        - ``schema.json`` (copied from ``self.schema_path``): feature layout
          metadata needed to rebuild the Parquet dataset.
        - ``ns_groups.json`` (copied from ``self.ns_groups_path`` when set
          and the file exists): NS-token grouping used to construct the
          tokenizer. Making a per-ckpt copy lets evaluation environments
          consume the checkpoint without having to ship the original
          project-level ``ns_groups.json``.
        - ``train_config.json`` (serialized from ``self.train_config``):
          full set of training-time hyperparameters. When ``ns_groups.json``
          is copied into ``ckpt_dir``, the ``ns_groups_json`` field is
          rewritten to the bare filename so that ``infer.py`` resolves it
          against ``ckpt_dir`` rather than the original absolute path on
          the training machine.
        """
        os.makedirs(ckpt_dir, exist_ok=True)
        if self.schema_path and os.path.exists(self.schema_path):
            shutil.copy2(self.schema_path, ckpt_dir)

        ns_groups_copied = False
        if self.ns_groups_path and os.path.exists(self.ns_groups_path):
            shutil.copy2(self.ns_groups_path, ckpt_dir)
            ns_groups_copied = True

        if self.train_config:
            import json
            cfg_to_dump = self.train_config
            if ns_groups_copied:
                # Override the stored path to a filename relative to ckpt_dir;
                # infer.py already falls back to `<ckpt_dir>/<basename>` when
                # the recorded path is not absolute, which keeps the ckpt
                # portable across hosts.
                cfg_to_dump = dict(self.train_config)
                cfg_to_dump['ns_groups_json'] = os.path.basename(
                    self.ns_groups_path)
            with open(os.path.join(ckpt_dir, 'train_config.json'), 'w') as f:
                json.dump(cfg_to_dump, f, indent=2)

    def _save_step_checkpoint(
        self,
        global_step: int,
        is_best: bool = False,
        skip_model_file: bool = False,
    ) -> str:
        """Save ``model.pt`` plus sidecar files under a ``global_step`` sub-dir.

        Args:
            global_step: current global step used to name the directory.
            is_best: whether this is a new-best checkpoint.
            skip_model_file: if True, skip writing ``model.pt`` (because the
                caller, e.g. EarlyStopping, has already persisted it to the
                same path). Sidecar files are still (re)written.

        Returns:
            The absolute path of the checkpoint directory.
        """
        dir_name = self._build_step_dir_name(global_step, is_best=is_best)
        ckpt_dir = os.path.join(self.save_dir, dir_name)
        os.makedirs(ckpt_dir, exist_ok=True)
        if not skip_model_file:
            torch.save(self.model.state_dict(), os.path.join(ckpt_dir, "model.pt"))
        self._write_sidecar_files(ckpt_dir)
        logging.info(f"Saved checkpoint to {ckpt_dir}/model.pt")
        return ckpt_dir

    def _remove_old_best_dirs(self) -> None:
        """Delete stale ``*.best_model`` directories so that only the latest
        best checkpoint is kept on disk.
        """
        pattern = os.path.join(self.save_dir, "global_step*.best_model")
        for old_dir in glob.glob(pattern):
            shutil.rmtree(old_dir)
            logging.info(f"Removed old best_model dir: {old_dir}")

    def _batch_to_device(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Move all tensors in ``batch`` to ``self.device`` (``non_blocking=True``,
        to cooperate with ``pin_memory``). Non-tensor values pass through.
        """
        device_batch: Dict[str, Any] = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                device_batch[k] = v.to(self.device, non_blocking=True)
            else:
                device_batch[k] = v
        return device_batch

    def _handle_validation_result(
        self,
        total_step: int,
        val_auc: float,
        val_logloss: float,
    ) -> None:
        """Persist a new-best checkpoint atomically.

        Flow (ordered to avoid leaving empty sidecar-only directories on disk):

        1. Decide whether ``val_auc`` is *likely* to beat the current best
           using the same threshold as ``EarlyStopping._is_not_improved``,
           so our pre-cleanup and EarlyStopping's internal save decision
           stay in sync.
        2. If unlikely, short-circuit: do nothing on disk. We must NOT
           touch ``self.early_stopping.checkpoint_path`` or call
           ``_write_sidecar_files`` because the target directory may not
           exist yet (sidecar-only dirs would otherwise be created here,
           producing checkpoints with missing ``model.pt``).
        3. If likely, point ``EarlyStopping`` at the canonical
           ``global_stepN.best_model/model.pt`` path, remove any stale
           ``*.best_model`` dirs, then run ``EarlyStopping`` (which writes
           ``model.pt`` when it actually confirms a new best).
        4. Only after ``EarlyStopping`` has confirmed a new best
           (``best_score != old_best``) do we write the sidecar files into
           the freshly-created directory; this is guarded so that a
           razor-close score that tripped ``is_likely_new_best`` but not
           ``EarlyStopping``'s own gate does not create a stray dir.
        """
        old_best = self.early_stopping.best_score
        is_likely_new_best = (
            old_best is None
            or val_auc > old_best + self.early_stopping.delta
        )
        if not is_likely_new_best:
            # No new best anticipated: leave disk untouched. The previous
            # best_model dir (with its model.pt + sidecars) remains valid.
            self.early_stopping(val_auc, self.model, {
                "best_val_AUC": val_auc,
                "best_val_logloss": val_logloss,
            })
            return

        # Point EarlyStopping at the canonical best-model location for this
        # step. Only done on the likely-new-best branch so that a skipped
        # save never leaks the unused path into EarlyStopping state.
        best_dir = os.path.join(
            self.save_dir,
            self._build_step_dir_name(total_step, is_best=True),
        )
        self.early_stopping.checkpoint_path = os.path.join(best_dir, "model.pt")

        # Remove stale best dirs first so EarlyStopping's write is the only
        # I/O needed when a new best is confirmed.
        self._remove_old_best_dirs()

        self.early_stopping(val_auc, self.model, {
            "best_val_AUC": val_auc,
            "best_val_logloss": val_logloss,
        })

        # Write sidecar files only when EarlyStopping actually confirmed a
        # new best and wrote model.pt. If the score tripped our heuristic
        # but EarlyStopping internally declined to save, skip to avoid
        # creating an empty (sidecar-only) checkpoint directory.
        if self.early_stopping.best_score != old_best and os.path.exists(
            self.early_stopping.checkpoint_path
        ):
            self._save_step_checkpoint(
                total_step, is_best=True, skip_model_file=True)

    def train(self) -> None:
        """Main training loop: iterates over epochs, performs step-level and
        epoch-level validation, triggers EarlyStopping and the periodic sparse
        re-initialization strategy.
        """
        logging.info("Start training (PCVRHyFormer)")
        self.model.train()
        total_step = 0
        import time

        for epoch in range(1, self.num_epochs + 1):
            loss_sum = 0.0
            interval_loss_sum = 0.0
            interval_steps = 0
            interval_logits = []
            interval_labels = []
            num_train_batches = len(self.train_loader)
            epoch_start_time = time.time()

            for step, batch in enumerate(self.train_loader, start=1):
                total_step += 1
                collect_grad_stats = (
                    self.log_every_n_steps > 0
                    and total_step % self.log_every_n_steps == 0
                )
                step_metrics = self._train_step(
                    batch, global_step=total_step,
                    collect_grad_stats=collect_grad_stats,
                )
                loss = float(step_metrics['loss'])
                loss_sum += loss
                interval_loss_sum += loss
                interval_steps += 1
                if self.log_every_n_steps > 0:
                    interval_logits.append(step_metrics['logits'])
                    interval_labels.append(step_metrics['labels'])

                if self.writer:
                    self.writer.add_scalar('Loss/train', loss, total_step)

                if collect_grad_stats:
                    train_stats = self._summarize_predictions(
                        torch.cat(interval_logits, dim=0),
                        torch.cat(interval_labels, dim=0),
                    )
                    avg_interval_loss = interval_loss_sum / max(interval_steps, 1)
                    self._last_train_auc_recent = train_stats['auc']
                    self._last_train_loss_recent = avg_interval_loss
                    logging.info(
                        f"Train step {total_step} (epoch {epoch}, batch {step}/{num_train_batches}) | "
                        f"loss_recent={avg_interval_loss:.6f}, "
                        f"auc_recent={train_stats['auc']:.6f}, "
                        f"label_rate={train_stats['label_rate']:.4f}, "
                        f"prob_mean={train_stats['prob_mean']:.4f}, "
                        f"pos_prob={train_stats['pos_prob_mean']:.4f}, "
                        f"neg_prob={train_stats['neg_prob_mean']:.4f}, "
                        f"dense_grad_norm={step_metrics.get('dense_grad_norm', 0.0):.4f}, "
                        f"sparse_grad_norm={step_metrics.get('sparse_grad_norm', 0.0):.4f}, "
                        f"clip_total_norm={step_metrics.get('clip_total_norm', 0.0):.4f}, "
                        f"dense_lr={step_metrics.get('dense_lr', 0.0):.6g}, "
                        f"sparse_lr={step_metrics.get('sparse_lr', 0.0):.6g}"
                    )
                    if self.writer:
                        self.writer.add_scalar('AUC/train_recent', train_stats['auc'], total_step)
                        self.writer.add_scalar('Prob/train_mean_recent', train_stats['prob_mean'], total_step)
                        self.writer.add_scalar('GradNorm/dense', step_metrics.get('dense_grad_norm', 0.0), total_step)
                        self.writer.add_scalar('GradNorm/sparse', step_metrics.get('sparse_grad_norm', 0.0), total_step)
                        self.writer.add_scalar('LR/dense', step_metrics.get('dense_lr', 0.0), total_step)
                        self.writer.add_scalar('LR/sparse', step_metrics.get('sparse_lr', 0.0), total_step)
                    interval_loss_sum = 0.0
                    interval_steps = 0
                    interval_logits = []
                    interval_labels = []

                # Step-level validation (only when eval_every_n_steps > 0).
                if self.eval_every_n_steps > 0 and total_step % self.eval_every_n_steps == 0:
                    logging.info(f"Evaluating at step {total_step}")
                    val_auc, val_logloss = self._evaluate_and_save(epoch, total_step)

                    if self.early_stopping.early_stop:
                        logging.info(f"Early stopping at step {total_step}")
                        self._finalize_swa(total_step)
                        return

            epoch_duration = time.time() - epoch_start_time
            steps_this_epoch = total_step - self._epoch_start_step
            self._epoch_start_step = total_step
            throughput = steps_this_epoch / max(epoch_duration, 1e-6)
            logging.info(
                f"Epoch {epoch} summary | "
                f"avg_loss={loss_sum / max(num_train_batches, 1):.6f}, "
                f"steps={steps_this_epoch}, "
                f"duration={epoch_duration:.0f}s, "
                f"throughput={throughput:.1f} steps/s"
            )

            val_auc, val_logloss = self._evaluate_and_save(epoch, total_step)
            # Backfill duration onto the just-appended row.
            if self._epoch_history:
                self._epoch_history[-1]['duration_sec'] = float(epoch_duration)

            if self.early_stopping.early_stop:
                logging.info(f"Early stopping at epoch {epoch}")
                break

            # After the configured epoch, reinitialize high-cardinality sparse
            # params (Embeddings) as a form of cold restart to reduce overfit.
            # Reference: KuaiShou Tech., "MultiEpoch: Reusing Training Data
            # for Click-Through Rate Prediction",
            # https://arxiv.org/pdf/2305.19531
            if epoch >= self.reinit_sparse_after_epoch and self.sparse_optimizer is not None:
                # Snapshot Adagrad state per parameter via data_ptr, so state
                # of low-cardinality embeddings can be preserved across rebuild.
                old_state: Dict[int, Any] = {}
                for group in self.sparse_optimizer.param_groups:
                    for p in group['params']:
                        if p.data_ptr() in self.sparse_optimizer.state:
                            old_state[p.data_ptr()] = self.sparse_optimizer.state[p]

                reinit_ptrs = self.model.reinit_high_cardinality_params(self.reinit_cardinality_threshold)
                sparse_params = self.model.get_sparse_params()
                self.sparse_optimizer = torch.optim.Adagrad(
                    sparse_params, lr=self.sparse_lr, weight_decay=self.sparse_weight_decay
                )
                # Restore optimizer state for low-cardinality embeddings only.
                restored = 0
                for p in sparse_params:
                    if p.data_ptr() not in reinit_ptrs and p.data_ptr() in old_state:
                        self.sparse_optimizer.state[p] = old_state[p.data_ptr()]
                        restored += 1
                logging.info(f"Rebuilt Adagrad optimizer after epoch {epoch}, "
                             f"restored optimizer state for {restored} low-cardinality params")

        # Reached here either by completing all epochs or by epoch-level
        # early stop (already broken out of the loop). Run SWA finalization
        # in both cases.
        self._finalize_swa(total_step)

        # Final summary: lets you eyeball valid-AUC trajectory, gap drift,
        # and embedding norm growth in one shot.
        self._log_epoch_summary_table()
        best_score = self.early_stopping.best_score
        best_path = self.early_stopping.checkpoint_path
        logging.info(
            f"Best ckpt | score={best_score}, path={best_path}"
        )

    def _evaluate_and_save(self, epoch: int, total_step: int) -> Tuple[float, float]:
        """Run validation under the EMA snapshot (when enabled), feed the
        result into EarlyStopping, then restore the live training weights.

        Putting the swap/restore around the EarlyStopping call has a useful
        side-effect: ``self.model.state_dict()`` captured by EarlyStopping is
        the EMA snapshot, so the on-disk best checkpoint is automatically the
        EMA checkpoint — no special-case save logic required.
        """
        if self.ema is not None:
            self.ema.apply_shadow(self.model)

        val_auc, val_logloss = self.evaluate(epoch=epoch)
        torch.cuda.empty_cache()

        tag = " [EMA]" if self.ema is not None else ""
        logging.info(
            f"Step {total_step} (epoch {epoch}) Validation{tag} | "
            f"AUC: {val_auc}, LogLoss: {val_logloss}"
        )
        eval_stats = self._last_eval_stats
        gap = None
        if self._last_train_auc_recent is not None:
            gap = self._last_train_auc_recent - val_auc
        logging.info(
            f"Validation detail{tag} | "
            f"n={eval_stats.get('n', 0.0):.0f}, "
            f"label_rate={eval_stats.get('label_rate', 0.0):.4f}, "
            f"prob_mean={eval_stats.get('prob_mean', 0.0):.4f}, "
            f"prob_std={eval_stats.get('prob_std', 0.0):.4f}, "
            f"p01={eval_stats.get('prob_p01', 0.0):.4f}, "
            f"p50={eval_stats.get('prob_p50', 0.0):.4f}, "
            f"p99={eval_stats.get('prob_p99', 0.0):.4f}, "
            f"pos_prob={eval_stats.get('pos_prob_mean', 0.0):.4f}, "
            f"neg_prob={eval_stats.get('neg_prob_mean', 0.0):.4f}, "
            f"train_auc_recent={self._last_train_auc_recent if self._last_train_auc_recent is not None else float('nan'):.6f}, "
            f"train_valid_gap={gap if gap is not None else float('nan'):.6f}"
        )
        diagnostics = self._collect_model_diagnostics()
        if diagnostics:
            logging.info(
                "Model diagnostics | " + ", ".join(
                    f"{key}={value:.6g}" for key, value in sorted(diagnostics.items())
                )
            )
        if self._last_sparse_norm_top5:
            top5_str = ", ".join(
                f"{name}={norm:.4f}"
                for name, norm in self._last_sparse_norm_top5
            )
            logging.info(f"Sparse emb top-5 mean row-norm | {top5_str}")
        n_nan = getattr(self, '_last_eval_nan_count', 0)
        n_total = getattr(self, '_last_eval_total_count', 0)
        if n_nan:
            logging.warning(f"Validation NaN | {n_nan}/{n_total} predictions ({n_nan / max(n_total, 1):.4%})")

        # Record this evaluation for the end-of-training summary table.
        self._epoch_history.append({
            'epoch': int(epoch),
            'step': int(total_step),
            'val_auc': float(val_auc),
            'val_loss': float(val_logloss),
            'train_recent': float(self._last_train_auc_recent)
                if self._last_train_auc_recent is not None else float('nan'),
            'gap': float(gap) if gap is not None else float('nan'),
            'pos_prob': float(eval_stats.get('pos_prob_mean', 0.0)),
            'neg_prob': float(eval_stats.get('neg_prob_mean', 0.0)),
            'emb_mean': float(diagnostics.get('sparse_emb_mean_norm', float('nan'))),
            'emb_max': float(diagnostics.get('sparse_emb_max_norm', float('nan'))),
            'duration_sec': 0.0,  # filled in by train() loop using its own timer
        })
        if self.writer:
            self.writer.add_scalar('AUC/valid', val_auc, total_step)
            self.writer.add_scalar('LogLoss/valid', val_logloss, total_step)
            self.writer.add_scalar('Prob/valid_mean', eval_stats.get('prob_mean', 0.0), total_step)
            self.writer.add_scalar('Prob/valid_pos_mean', eval_stats.get('pos_prob_mean', 0.0), total_step)
            self.writer.add_scalar('Prob/valid_neg_mean', eval_stats.get('neg_prob_mean', 0.0), total_step)
            if gap is not None:
                self.writer.add_scalar('AUC/train_valid_gap_recent', gap, total_step)
            for key, value in diagnostics.items():
                self.writer.add_scalar(f'Diagnostics/{key}', value, total_step)

        self._handle_validation_result(total_step, val_auc, val_logloss)

        if self.ema is not None:
            self.ema.restore(self.model)
        self.model.train()
        return val_auc, val_logloss

    def _finalize_swa(self, total_step: int) -> None:
        """At end of training: if SWA accumulated at least one snapshot,
        evaluate it once and overwrite the best checkpoint when (and only
        when) it beats the current best score recorded by EarlyStopping.

        Only the EarlyStopping in-memory state and the on-disk best ckpt
        file are touched; sidecar files (schema.json, train_config.json)
        are reused as-is because none of them depend on which weight
        average produced the snapshot.
        """
        if self.swa is None or self.swa.n_avg <= 0:
            return

        logging.info(f"Finalizing SWA: n_avg={self.swa.n_avg}")
        self.swa.apply_shadow(self.model)
        try:
            swa_auc, swa_logloss = self.evaluate(epoch=-1)
            torch.cuda.empty_cache()
            logging.info(
                f"SWA validation | AUC: {swa_auc}, LogLoss: {swa_logloss} "
                f"(current best={self.early_stopping.best_score})"
            )
            best = self.early_stopping.best_score
            improved = (
                best is None
                or swa_auc > best + self.early_stopping.delta
            )
            if improved and self.early_stopping.checkpoint_path:
                logging.info(
                    f"SWA beats current best ({swa_auc} > {best}); "
                    f"overwriting best checkpoint at {self.early_stopping.checkpoint_path}"
                )
                # Reuse EarlyStopping.save_checkpoint so log/path conventions
                # stay consistent with the in-loop best save.
                self.early_stopping.save_checkpoint(swa_auc, self.model)
                self.early_stopping.best_score = swa_auc
                self.early_stopping.best_extra_metrics = {
                    "best_val_AUC": swa_auc,
                    "best_val_logloss": swa_logloss,
                    "weight_average": "swa",
                }
            else:
                logging.info("SWA did not improve over best; keeping existing checkpoint.")
        finally:
            # SWA finalization is the very last training step; restoring is
            # mostly for cleanliness in case the caller keeps the trainer alive.
            self.swa.restore(self.model)

    def _make_model_input(self, device_batch: Dict[str, Any]) -> ModelInput:
        """Construct a ``ModelInput`` NamedTuple from a device_batch dict."""
        seq_domains = device_batch['_seq_domains']
        seq_data: Dict[str, torch.Tensor] = {}
        seq_lens: Dict[str, torch.Tensor] = {}
        seq_time_buckets: Dict[str, torch.Tensor] = {}
        seq_time_feats: Dict[str, torch.Tensor] = {}
        for domain in seq_domains:
            seq_data[domain] = device_batch[domain]
            seq_lens[domain] = device_batch[f'{domain}_len']
            B = device_batch[domain].shape[0]
            L = device_batch[domain].shape[2]
            seq_time_buckets[domain] = device_batch.get(
                f'{domain}_time_bucket',
                torch.zeros(B, L, dtype=torch.long, device=self.device))
            seq_time_feats[domain] = device_batch.get(
                f'{domain}_time_feats',
                torch.zeros(B, L, 12, dtype=torch.float32, device=self.device))
        B_cur = device_batch['user_int_feats'].shape[0]
        attr_hit_feats = device_batch.get(
            'attr_hit_feats',
            torch.zeros(B_cur, 0, dtype=torch.float32, device=self.device))
        return ModelInput(
            user_int_feats=device_batch['user_int_feats'],
            item_int_feats=device_batch['item_int_feats'],
            user_dense_feats=device_batch['user_dense_feats'],
            item_dense_feats=device_batch['item_dense_feats'],
            user_int_missing_feats=device_batch['user_int_missing_feats'],
            item_int_missing_feats=device_batch['item_int_missing_feats'],
            user_dense_missing_feats=device_batch['user_dense_missing_feats'],
            timestamp=device_batch['timestamp'],
            seq_data=seq_data,
            seq_lens=seq_lens,
            seq_time_buckets=seq_time_buckets,
            seq_time_feats=seq_time_feats,
            attr_hit_feats=attr_hit_feats,
        )

    def _compute_pointwise_loss(
        self, logits_1d: torch.Tensor, label: torch.Tensor
    ) -> torch.Tensor:
        """Apply BCE or focal loss to a 1D logits tensor."""
        if self.loss_type == 'focal':
            return sigmoid_focal_loss(
                logits_1d, label, alpha=self.focal_alpha, gamma=self.focal_gamma)
        return F.binary_cross_entropy_with_logits(logits_1d, label)

    def _pairwise_ranking_loss(
        self, logits_1d: torch.Tensor, label: torch.Tensor
    ) -> torch.Tensor:
        """Margin-based pairwise ranking loss: enforce ``logit_pos > logit_neg``.

        Returns a 0-dim tensor; returns 0.0 when the current batch does not
        contain both positive and negative samples (e.g. very imbalanced
        batches). Samples are drawn without replacement from the same batch
        and ``pairwise_ranking_num_pairs`` controls how many pairs are formed
        (``<=0`` means use as many as available).
        """
        zero = logits_1d.new_zeros(())
        with torch.no_grad():
            pos_idx = torch.nonzero(label > 0.5, as_tuple=False).flatten()
            neg_idx = torch.nonzero(label < 0.5, as_tuple=False).flatten()
            if pos_idx.numel() == 0 or neg_idx.numel() == 0:
                return zero
            num_avail = min(pos_idx.numel(), neg_idx.numel())
            if self.pairwise_ranking_num_pairs > 0:
                num_pairs = min(self.pairwise_ranking_num_pairs, int(num_avail))
            else:
                num_pairs = int(num_avail)
            if num_pairs <= 0:
                return zero
            pos_perm = pos_idx[torch.randperm(pos_idx.numel(), device=logits_1d.device)[:num_pairs]]
            neg_perm = neg_idx[torch.randperm(neg_idx.numel(), device=logits_1d.device)[:num_pairs]]
        diff = logits_1d[pos_perm] - logits_1d[neg_perm]
        # Margin hinge: encourages the positive logit to exceed the negative
        # by at least ``self.pairwise_ranking_margin``.
        return F.relu(self.pairwise_ranking_margin - diff).mean()

    def _forward_with_aux(
        self, model_input: ModelInput
    ) -> Tuple[torch.Tensor, list]:
        """Return ``(final_logits, aux_logits_list)``.

        Routes through ``model.forward_train`` when the underlying model
        exposes it (so we also pick up shared-block-loop process supervision).
        Falls back to the plain ``forward`` otherwise. ``self.use_compile``
        always takes the plain path because ``torch.compile`` does not
        support multiple-output graph functions transparently.
        """
        if self.use_compile or not self._has_forward_train:
            logits = self.forward_model(model_input)
            return logits, []
        # ``model.forward_train`` is not wrapped by torch.compile, but that
        # is fine for the non-compile path used by all current experiments.
        return self.model.forward_train(model_input)  # type: ignore[attr-defined]

    def _train_step(
        self,
        batch: Dict[str, Any],
        global_step: int = 0,
        collect_grad_stats: bool = False,
    ) -> Dict[str, Any]:
        """Run a single training step and return scalar + lightweight diagnostics."""
        device_batch = self._batch_to_device(batch)
        label = device_batch['label'].float()

        self.dense_optimizer.zero_grad()
        if self.sparse_optimizer is not None:
            self.sparse_optimizer.zero_grad()

        model_input = self._make_model_input(device_batch)
        with self._autocast_context():
            logits, aux_logits_list = self._forward_with_aux(model_input)  # (B, 1) + list
        logits = logits.squeeze(-1)  # (B,)

        loss_logits = logits.float()
        loss = self._compute_pointwise_loss(loss_logits, label)
        if aux_logits_list and self.loop_aux_loss_weight > 0:
            # Process-supervision: same pointwise loss applied to every
            # intermediate loop's logits. The weight is shared across loops
            # to keep the aux signal small compared to the main loss.
            aux_loss_total: torch.Tensor = loss_logits.new_zeros(())
            for aux_logits in aux_logits_list:
                aux_1d = aux_logits.squeeze(-1).float()
                aux_loss_total = aux_loss_total + self._compute_pointwise_loss(aux_1d, label)
            loss = loss + self.loop_aux_loss_weight * aux_loss_total
        if self.use_pairwise_ranking_loss and self.pairwise_ranking_weight > 0:
            loss = loss + self.pairwise_ranking_weight * self._pairwise_ranking_loss(
                loss_logits, label)
        if self.use_amp_scaler:
            self.grad_scaler.scale(loss).backward()
            self.grad_scaler.unscale_(self.dense_optimizer)
            if self.sparse_optimizer is not None:
                self.grad_scaler.unscale_(self.sparse_optimizer)
        else:
            loss.backward()
        dense_grad_norm = 0.0
        sparse_grad_norm = 0.0
        if collect_grad_stats:
            dense_grad_norm = self._optimizer_grad_norm(self.dense_optimizer)
            sparse_grad_norm = self._optimizer_grad_norm(self.sparse_optimizer)
        # foreach=False: avoids a PyTorch _foreach_norm CUDA kernel bug observed
        # with certain tensor shapes in this project.
        clip_total_norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), max_norm=1.0, foreach=False)

        if self.use_amp_scaler:
            self.grad_scaler.step(self.dense_optimizer)
            if self.sparse_optimizer is not None:
                self.grad_scaler.step(self.sparse_optimizer)
            self.grad_scaler.update()
        else:
            self.dense_optimizer.step()
            if self.sparse_optimizer is not None:
                self.sparse_optimizer.step()
        self._step_dense_lr_scheduler()

        # Weight averaging updates (after optimizer step, before returning).
        #
        # EMA: lazily initialized on the first step at or after ema_start_step.
        # Shadow is seeded from current (trained) weights at that moment, so
        # neither random-init weights nor early-epoch noise contaminates it.
        if self.use_ema and global_step >= self._ema_start_step:
            if not self._ema_initialized:
                self.ema = EMA(self.model, decay=self.ema_decay)
                self._ema_initialized = True
                logging.info(
                    f"EMA shadow initialized at step {global_step} "
                    f"(ema_start_step={self._ema_start_step}, "
                    f"decay={self.ema_decay})"
                )
            else:
                self.ema.update(self.model)

        if (
            self.swa is not None
            and global_step >= self.swa_start_step
            and (global_step - self.swa_start_step) % self.swa_freq == 0
        ):
            self.swa.update(self.model)

        return {
            'loss': float(loss.item()),
            'logits': loss_logits.detach().cpu(),
            'labels': label.detach().cpu(),
            'dense_grad_norm': dense_grad_norm,
            'sparse_grad_norm': sparse_grad_norm,
            'clip_total_norm': float(clip_total_norm.detach().cpu().item()
                                     if isinstance(clip_total_norm, torch.Tensor)
                                     else clip_total_norm),
            'dense_lr': self._first_lr(self.dense_optimizer),
            'sparse_lr': self._first_lr(self.sparse_optimizer),
        }

    def evaluate(self, epoch: Optional[int] = None) -> Tuple[float, float]:
        """Run validation over ``self.valid_loader`` and return ``(AUC, logloss)``.

        NaN predictions (which can arise from exploding gradients) are filtered
        out before computing both metrics.
        """
        logging.info("Start Evaluation (PCVRHyFormer) - validation")
        self.model.eval()
        if not epoch:
            epoch = -1

        all_logits_list = []
        all_labels_list = []

        with torch.no_grad():
            for step, batch in enumerate(self.valid_loader, start=1):
                logits, labels = self._evaluate_step(batch)
                all_logits_list.append(logits.detach().cpu())
                all_labels_list.append(labels.detach().cpu())

        all_logits = torch.cat(all_logits_list, dim=0)
        all_labels = torch.cat(all_labels_list, dim=0).long()

        # Binary AUC via sklearn.
        probs = torch.sigmoid(all_logits).numpy()
        labels_np = all_labels.numpy()
        nan_mask = np.isnan(probs)

        # Filter NaN predictions (may appear if gradients explode).
        n_nan = int(nan_mask.sum())
        if n_nan:
            logging.warning(f"[Evaluate] {n_nan}/{len(probs)} predictions are NaN, filtering them out")
            valid_mask = ~nan_mask
            probs = probs[valid_mask]
            labels_np = labels_np[valid_mask]
        # Stash NaN count and effective sample count for downstream diagnostics.
        self._last_eval_nan_count: int = n_nan
        self._last_eval_total_count: int = int(len(all_logits))

        if len(probs) == 0 or len(np.unique(labels_np)) < 2:
            auc = 0.0
        else:
            auc = float(roc_auc_score(labels_np, probs))

        # Binary logloss (same NaN filtering).
        valid_logits = all_logits[~torch.isnan(all_logits)]
        valid_labels = all_labels[~torch.isnan(all_logits)]
        if len(valid_logits) > 0:
            logloss = F.binary_cross_entropy_with_logits(valid_logits, valid_labels.float()).item()
        else:
            logloss = float('inf')

        self._last_eval_stats = self._summarize_predictions(valid_logits, valid_labels)
        self._last_eval_stats['logloss'] = float(logloss)
        return auc, logloss

    def _evaluate_step(
        self, batch: Dict[str, Any]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run a single validation step and return ``(logits, labels)``."""
        device_batch = self._batch_to_device(batch)
        label = device_batch['label']

        model_input = self._make_model_input(device_batch)
        with self._autocast_context():
            if self.use_compile:
                logits = self.forward_model(model_input)  # (B, 1)
            else:
                logits, _ = self.model.predict(model_input)  # (B, 1), (B, D)
        logits = logits.squeeze(-1)  # (B,)

        return logits.float(), label
