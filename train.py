"""PCVRHyFormer training entry point (self-contained baseline).

Usage:
    python train.py [--num_epochs 10] [--batch_size 256] ...

Environment variables (take precedence over CLI flags):
    TRAIN_DATA_PATH  Training data directory (*.parquet + schema.json)
    TRAIN_CKPT_PATH  Checkpoint output directory
    TRAIN_LOG_PATH   Log directory
"""

import os
import json
import argparse
import logging
from pathlib import Path
from typing import List, Tuple

import torch

from utils import set_seed, EarlyStopping, create_logger
from dataset import FeatureSchema, get_pcvr_data, NUM_TIME_BUCKETS
from model import PCVRHyFormer
from trainer import PCVRHyFormerRankingTrainer


def build_feature_specs(
    schema: FeatureSchema,
    per_position_vocab_sizes: List[int],
) -> List[Tuple[int, int, int]]:
    """Build feature_specs of the form ``[(vocab_size, offset, length), ...]``
    ordered by the positions recorded in ``schema.entries``.
    """
    specs: List[Tuple[int, int, int]] = []
    for fid, offset, length in schema.entries:
        vs = max(per_position_vocab_sizes[offset:offset + length])
        specs.append((vs, offset, length))
    return specs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PCVRHyFormer Training")

    # Paths (environment variables take precedence).
    parser.add_argument('--data_dir', type=str, default=None,
                        help='Training data directory (env: TRAIN_DATA_PATH)')
    parser.add_argument('--schema_path', type=str, default=None,
                        help='Schema JSON path (defaults to <data_dir>/schema.json)')
    parser.add_argument('--ckpt_dir', type=str, default=None,
                        help='Checkpoint output directory (env: TRAIN_CKPT_PATH)')
    parser.add_argument('--log_dir', type=str, default=None,
                        help='Log directory (env: TRAIN_LOG_PATH)')

    # Training hyperparameters.
    parser.add_argument('--batch_size', type=int, default=256,
                        help='Batch size for both training and validation')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate for dense parameters (AdamW)')
    parser.add_argument('--lr_scheduler', type=str, default='none',
                        choices=['none', 'cosine'],
                        help='Dense AdamW learning-rate scheduler')
    parser.add_argument('--lr_warmup_ratio', type=float, default=0.0,
                        help='Warmup ratio for dense AdamW scheduler')
    parser.add_argument('--num_epochs', type=int, default=999,
                        help='Maximum number of training epochs '
                             '(typically terminated earlier by early stopping)')
    parser.add_argument('--patience', type=int, default=5,
                        help='Early-stopping patience '
                             '(number of validations without improvement)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--device', type=str,
                        default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='Training device, e.g. cuda or cpu')

    # Data pipeline.
    parser.add_argument('--num_workers', type=int, default=16,
                        help='Number of DataLoader workers')
    parser.add_argument('--buffer_batches', type=int, default=20,
                        help='Shuffle buffer size, in units of batches. '
                             'Lower values reduce memory usage.')
    parser.add_argument('--train_ratio', type=float, default=1.0,
                        help='Fraction of training Row Groups to use (takes the first N%)')
    parser.add_argument('--valid_ratio', type=float, default=0.1,
                        help='Fraction of all Row Groups used for validation (takes the tail)')
    parser.add_argument('--eval_every_n_steps', type=int, default=0,
                        help='Run validation every N steps '
                             '(0 = only at the end of each epoch)')
    parser.add_argument('--log_every_n_steps', type=int, default=200,
                        help='Log training diagnostics every N steps '
                             '(0 disables step-level training diagnostics)')
    parser.add_argument('--seq_max_lens', type=str,
                        default='seq_a:256,seq_b:256,seq_c:512,seq_d:512',
                        help='Per-domain sequence truncation, format: seq_d:256,seq_c:128')

    # Model hyperparameters.
    parser.add_argument('--d_model', type=int, default=64,
                        help='Backbone hidden dimension (output size of each block)')
    parser.add_argument('--emb_dim', type=int, default=64,
                        help='Per-Embedding-table dimension (before projection)')
    parser.add_argument('--num_queries', type=int, default=1,
                        help='Number of Query tokens generated independently per sequence domain')
    parser.add_argument('--num_hyformer_blocks', type=int, default=2,
                        help='Number of stacked MultiSeqHyFormerBlock layers')
    parser.add_argument('--num_heads', type=int, default=4,
                        help='Number of attention heads (must satisfy d_model %% num_heads == 0)')
    parser.add_argument('--seq_encoder_type', type=str, default='transformer',
                        choices=['swiglu', 'transformer', 'longer'],
                        help='Sequence encoder variant: '
                             'swiglu = SwiGLU without attention, '
                             'transformer = standard self-attention, '
                             'longer = Top-K compressed encoder '
                             '(only this variant consumes --seq_top_k / --seq_causal)')
    parser.add_argument('--hidden_mult', type=int, default=4,
                        help='FFN inner-dim multiplier relative to d_model')
    parser.add_argument('--dropout_rate', type=float, default=0.01,
                        help='Dropout rate for the backbone '
                             '(seq id-embedding dropout is twice this value)')
    parser.add_argument('--seq_top_k', type=int, default=50,
                        help='Number of most-recent tokens kept by LongerEncoder '
                             '(only effective when --seq_encoder_type=longer)')
    parser.add_argument('--seq_causal', action='store_true', default=False,
                        help='Whether the LongerEncoder self-attention uses a causal mask '
                             '(only effective when --seq_encoder_type=longer)')
    parser.add_argument('--action_num', type=int, default=1,
                        help='Classifier output dimension '
                             '(1 = single binary-classification logit; >1 = multi-label)')
    parser.add_argument('--use_time_buckets', action='store_true', default=True,
                        help='Enable the time-bucket embedding (default on). '
                             'The actual bucket count is uniquely determined by '
                             'dataset.BUCKET_BOUNDARIES; this flag is a pure on/off switch.')
    parser.add_argument('--no_time_buckets', dest='use_time_buckets', action='store_false',
                        help='Disable the time-bucket embedding')
    parser.add_argument('--rank_mixer_mode', type=str, default='full',
                        choices=['full', 'ffn_only', 'none'],
                        help='RankMixerBlock mode: '
                             'full = token mixing + per-token FFN (requires d_model divisible by T), '
                             'ffn_only = per-token FFN only, '
                             'none = identity passthrough')
    parser.add_argument('--use_rope', action='store_true', default=False,
                        help='Enable RoPE positional encoding in sequence attention')
    parser.add_argument('--rope_base', type=float, default=10000.0,
                        help='RoPE base frequency (default 10000)')
    parser.add_argument('--use_global_time_features', action='store_true', default=False,
                        help='Add cyclic global timestamp features to the final representation')
    parser.add_argument('--global_time_scale', type=float, default=1.0,
                        help='Scale applied to cyclic global timestamp features')
    parser.add_argument('--use_global_day_bucket', action='store_true', default=False,
                        help='Add a coarse absolute day bucket embedding from timestamp')
    parser.add_argument('--use_global_seq_len_features', action='store_true', default=False,
                        help='Add per-domain sequence length features to the final representation')
    parser.add_argument('--use_dense_group_projector', action='store_true', default=False,
                        help='Project semantic user dense groups before merging to one dense token')
    parser.add_argument('--use_dense_stat_log1p', action='store_true', default=False,
                        help='Apply log1p compression to positive user dense statistic features 62-66')
    parser.add_argument('--use_missing_indicators', action='store_true', default=False,
                        help='Add explicit missing-value indicator projections to existing tokens')
    parser.add_argument('--use_seq_recency_gate', action='store_true', default=False,
                        help='Add a zero-init residual gate from sequence time buckets to sequence tokens')
    parser.add_argument('--use_seq_time_features_12', action='store_true', default=False,
                        help='Add 12 continuous per-position sequence time features '
                             'as a zero-init residual to sequence tokens')
    parser.add_argument('--use_seq_position_embedding', action='store_true', default=False,
                        help='Add learnable sequence position embeddings to sequence tokens')
    parser.add_argument('--use_seq_position_gate', action='store_true', default=False,
                        help='Add a zero-init residual gate from sequence position only')
    parser.add_argument('--use_seq_content_time_pos_gate', action='store_true', default=False,
                        help='Add a zero-init residual gate from sequence content + time + position')
    parser.add_argument('--seq_position_max_len', type=int, default=4096,
                        help='Maximum sequence position id for content-time-position gate')
    parser.add_argument('--seq_position_bucket_mode', type=str, default='none',
                        choices=['none', 'log2'],
                        help='Position id bucketing for sequence position features')
    parser.add_argument('--use_hstu_u_gate', action='store_true', default=False,
                        help='Use HSTU-style SiLU U gate on attention outputs instead of sigmoid query gate')
    parser.add_argument('--use_rankmixer_token_gate', action='store_true', default=False,
                        help='Add a zero-init U-style gate to decoded query + NS tokens before RankMixer')
    parser.add_argument('--use_final_ns_residual', action='store_true', default=False,
                        help='Add zero-init residual from final NS tokens to final representation')
    parser.add_argument('--use_target_din_branch', action='store_true', default=False,
                        help='Add zero-init DIN-style item-targeted sequence pooling branch')
    parser.add_argument('--use_raw_seq_din', action='store_true', default=False,
                        help='When combined with --use_target_din_branch, the DIN branch attends '
                             'to pre-encoder sequence embeddings (raw token_emb) instead of '
                             'curr_seqs. No effect if --use_target_din_branch is off.')
    parser.add_argument('--ns_fid_order_mode', type=str, default='default',
                        choices=['default', 'random', 'semantic'],
                        help='RankMixerNSTokenizer fid emission order: '
                             "default = walk groups in given order; "
                             "random = deterministic random permutation (seeded); "
                             "semantic = sort by fid index for intra-chunk locality")
    parser.add_argument('--ns_fid_order_seed', type=int, default=42,
                        help='Seed for --ns_fid_order_mode random (ignored otherwise)')
    parser.add_argument('--use_shared_block_loop', action='store_true', default=False,
                        help='Shared-block loop (LoopCTR style): reuse ONE MultiSeqHyFormerBlock '
                             'for --loop_num_loops rounds. num_hyformer_blocks is ignored when '
                             'this is on.')
    parser.add_argument('--loop_num_loops', type=int, default=2,
                        help='Number of loop rounds when --use_shared_block_loop is on')
    parser.add_argument('--loop_aux_loss_weight', type=float, default=0.3,
                        help='Weight applied to every per-loop intermediate logit loss '
                             '(process supervision). 0 disables the auxiliary loss.')
    parser.add_argument('--use_attr_hit_features', action='store_true', default=False,
                        help='A2: EDA-confirmed attribute hard-hit features: '
                             'for each of 6 (item_fid, seq_domain, seq_fid) pairs '
                             'compute (hit_flag, log1p_hit_count)) and add as a '
                             'zero-init residual to the user_dense token.')
    parser.add_argument('--use_ue_pair_fusion', action='store_true', default=False,
                        help='Explicitly fuse paired user_int_feats_{62-66,89-91} '
                             'with user_dense_feats_{62-66,89-91} via per-pair gate. '
                             'Paired int columns are zeroed in RankMixer and paired '
                             'dense columns are zeroed in the dense projector so the '
                             'signal is not double-counted. Zero-init residual on '
                             'user_dense_tok keeps the baseline intact when off.')
    parser.add_argument('--use_pairwise_ranking_loss', action='store_true', default=False,
                        help='Add an in-batch pairwise hinge ranking auxiliary loss')
    parser.add_argument('--pairwise_ranking_weight', type=float, default=0.1,
                        help='Weight on the pairwise ranking auxiliary loss')
    parser.add_argument('--pairwise_ranking_margin', type=float, default=1.0,
                        help='Hinge margin used by the pairwise ranking auxiliary loss')
    parser.add_argument('--pairwise_ranking_num_pairs', type=int, default=0,
                        help='Number of pos/neg pairs per batch (0 = use all available pairs)')

    # S3: weight averaging. Both EMA and SWA emit a single output checkpoint,
    # so each is competition-compliant on its own and may also be combined.
    parser.add_argument('--use_ema', action='store_true', default=False,
                        help='Maintain an exponential moving average of model '
                             'parameters; valid runs against EMA weights and the '
                             'on-disk best checkpoint is the EMA snapshot.')
    parser.add_argument('--ema_decay', type=float, default=0.999,
                        help='EMA decay (typical: 0.999 / 0.9999). Higher = slower '
                             'adaptation, smoother trajectory.')
    parser.add_argument('--ema_start_step', type=int, default=0,
                        help='Step index from which EMA accumulation begins (default 0 '
                             '= first step). Set to skip noisy early-training phases, '
                             'e.g. --ema_start_step 7000 skips roughly the first 2 epochs '
                             'when each epoch is ~3624 steps.')
    parser.add_argument('--use_swa', action='store_true', default=False,
                        help='Accumulate a simple weight average. At training end '
                             'the SWA snapshot is evaluated once and overwrites '
                             'the best checkpoint when it scores strictly higher.')
    parser.add_argument('--swa_start_step', type=int, default=0,
                        help='Step index from which SWA accumulation begins. '
                             'Set above 0 to skip noisy early-training weights.')
    parser.add_argument('--swa_freq', type=int, default=100,
                        help='Accumulate one SWA snapshot every N steps after '
                             'swa_start_step.')

    # Runtime performance controls.
    parser.add_argument('--use_amp', action='store_true', default=False,
                        help='Enable CUDA autocast mixed precision for training')
    parser.add_argument('--amp_dtype', type=str, default='bf16',
                        choices=['bf16', 'fp16'],
                        help='AMP dtype. bf16 is usually more stable for CTR models.')
    parser.add_argument('--use_compile', action='store_true', default=False,
                        help='Use torch.compile for model forward during training')
    parser.add_argument('--compile_mode', type=str, default='default',
                        choices=['default', 'reduce-overhead', 'max-autotune'],
                        help='torch.compile mode')

    # Loss function.
    parser.add_argument('--loss_type', type=str, default='bce', choices=['bce', 'focal'],
                        help='Loss type: bce = BCEWithLogits, focal = Focal Loss')
    parser.add_argument('--focal_alpha', type=float, default=0.1,
                        help='Focal Loss positive-class weight alpha '
                             '(effective only when --loss_type=focal)')
    parser.add_argument('--focal_gamma', type=float, default=2.0,
                        help='Focal Loss focusing parameter gamma '
                             '(effective only when --loss_type=focal)')

    # Sparse optimizer.
    parser.add_argument('--sparse_lr', type=float, default=0.05,
                        help='Learning rate for sparse parameters (Adagrad over Embeddings)')
    parser.add_argument('--sparse_weight_decay', type=float, default=0.0,
                        help='Weight decay for sparse parameters (Adagrad over Embeddings)')
    parser.add_argument('--reinit_sparse_after_epoch', type=int, default=1,
                        help='Starting from the N-th epoch, at the end of every epoch '
                             're-initialize Embeddings with vocab_size > '
                             '--reinit_cardinality_threshold and rebuild the Adagrad '
                             'optimizer state (cold-restart trick for high-cardinality '
                             'features to reduce overfitting)')
    parser.add_argument('--reinit_cardinality_threshold', type=int, default=0,
                        help='Cardinality threshold used by the re-init strategy: '
                             'Embeddings whose vocab_size exceeds this value are reset '
                             'at each epoch end (0 = never reset any Embedding)')

    # Embedding construction control.
    parser.add_argument('--emb_skip_threshold', type=int, default=0,
                        help='At model construction time, features whose vocab_size '
                             'exceeds this value get no Embedding and are represented '
                             'by a zero vector at forward time (0 = no skipping; '
                             'all features get an Embedding). Useful for saving GPU '
                             'memory on ultra-high-cardinality features.')
    parser.add_argument('--seq_id_threshold', type=int, default=10000,
                        help='Within the sequence tokenizer, features with vocab_size '
                             'exceeding this value are treated as id features and receive '
                             'extra dropout(rate*2) during training to reduce overfitting. '
                             'Features at or below this threshold are treated as side-info '
                             'and receive no extra dropout.')

    _default_ns_groups = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), 'ns_groups.json')
    parser.add_argument('--ns_groups_json', type=str, default=_default_ns_groups,
                        help='Path to the NS-groups JSON file. If it does not exist, '
                             'each feature is placed in its own singleton group.')

    # NS tokenizer variant.
    parser.add_argument('--ns_tokenizer_type', type=str, default='rankmixer',
                        choices=['group', 'rankmixer'],
                        help='NS tokenizer variant: '
                             'group = project each group to one token, '
                             'rankmixer = concatenate all embeddings then split into '
                             'equal-size chunks (token count is tunable)')
    parser.add_argument('--user_ns_tokens', type=int, default=0,
                        help='Number of user NS tokens in rankmixer mode '
                             '(0 = automatically use the number of user groups)')
    parser.add_argument('--item_ns_tokens', type=int, default=0,
                        help='Number of item NS tokens in rankmixer mode '
                             '(0 = automatically use the number of item groups)')

    args = parser.parse_args()

    # Environment variables take precedence.
    args.data_dir = os.environ.get('TRAIN_DATA_PATH', args.data_dir)
    args.ckpt_dir = os.environ.get('TRAIN_CKPT_PATH', args.ckpt_dir)
    args.log_dir = os.environ.get('TRAIN_LOG_PATH', args.log_dir)
    args.tf_events_dir = os.environ.get('TRAIN_TF_EVENTS_PATH')

    return args


def main() -> None:
    args = parse_args()

    # Create output directories.
    Path(args.ckpt_dir).mkdir(parents=True, exist_ok=True)
    Path(args.log_dir).mkdir(parents=True, exist_ok=True)
    Path(args.tf_events_dir).mkdir(parents=True, exist_ok=True)

    # Initialize logger and RNG.
    set_seed(args.seed)
    create_logger(os.path.join(args.log_dir, 'train.log'))
    logging.info(f"Args: {vars(args)}")

    from torch.utils.tensorboard import SummaryWriter
    writer = SummaryWriter(args.tf_events_dir)

    # ---- Data loading ----
    if args.schema_path:
        schema_path = args.schema_path
    else:
        schema_path = os.path.join(args.data_dir, 'schema.json')

    if not os.path.exists(schema_path):
        raise FileNotFoundError(f"schema file not found at {schema_path}")

    # Parse per-domain sequence-length overrides.
    seq_max_lens = {}
    if args.seq_max_lens:
        for pair in args.seq_max_lens.split(','):
            k, v = pair.split(':')
            seq_max_lens[k.strip()] = int(v.strip())
        logging.info(f"Seq max_lens override: {seq_max_lens}")

    logging.info("Using Parquet data format (IterableDataset)")
    train_loader, valid_loader, pcvr_dataset = get_pcvr_data(
        data_dir=args.data_dir,
        schema_path=schema_path,
        batch_size=args.batch_size,
        valid_ratio=args.valid_ratio,
        train_ratio=args.train_ratio,
        num_workers=args.num_workers,
        buffer_batches=args.buffer_batches,
        seed=args.seed,
        seq_max_lens=seq_max_lens,
        use_attr_hit_features=args.use_attr_hit_features,
        use_seq_time_features_12=args.use_seq_time_features_12,
    )

    # ---- NS groups ----
    if args.ns_groups_json and os.path.exists(args.ns_groups_json):
        logging.info(f"Loading NS groups from {args.ns_groups_json}")
        with open(args.ns_groups_json, 'r') as f:
            ns_groups_cfg = json.load(f)
        user_fid_to_idx = {fid: i for i, (fid, _, _) in enumerate(pcvr_dataset.user_int_schema.entries)}
        item_fid_to_idx = {fid: i for i, (fid, _, _) in enumerate(pcvr_dataset.item_int_schema.entries)}
        user_ns_groups = [[user_fid_to_idx[f] for f in fids] for fids in ns_groups_cfg['user_ns_groups'].values()]
        item_ns_groups = [[item_fid_to_idx[f] for f in fids] for fids in ns_groups_cfg['item_ns_groups'].values()]
        logging.info(f"User NS groups ({len(user_ns_groups)}): {list(ns_groups_cfg['user_ns_groups'].keys())}")
        logging.info(f"Item NS groups ({len(item_ns_groups)}): {list(ns_groups_cfg['item_ns_groups'].keys())}")
    else:
        logging.info("No NS groups JSON found, using default: each feature as one group")
        user_ns_groups = [[i] for i in range(len(pcvr_dataset.user_int_schema.entries))]
        item_ns_groups = [[i] for i in range(len(pcvr_dataset.item_int_schema.entries))]

    # ---- Build model ----
    user_int_feature_specs = build_feature_specs(
        pcvr_dataset.user_int_schema, pcvr_dataset.user_int_vocab_sizes)
    item_int_feature_specs = build_feature_specs(
        pcvr_dataset.item_int_schema, pcvr_dataset.item_int_vocab_sizes)

    model_args = {
        "user_int_feature_specs": user_int_feature_specs,
        "item_int_feature_specs": item_int_feature_specs,
        "user_dense_dim": pcvr_dataset.user_dense_schema.total_dim,
        "item_dense_dim": pcvr_dataset.item_dense_schema.total_dim,
        "user_dense_feature_specs": list(pcvr_dataset.user_dense_schema.entries),
        "seq_vocab_sizes": pcvr_dataset.seq_domain_vocab_sizes,
        "user_ns_groups": user_ns_groups,
        "item_ns_groups": item_ns_groups,
        "d_model": args.d_model,
        "emb_dim": args.emb_dim,
        "num_queries": args.num_queries,
        "num_hyformer_blocks": args.num_hyformer_blocks,
        "num_heads": args.num_heads,
        "seq_encoder_type": args.seq_encoder_type,
        "hidden_mult": args.hidden_mult,
        "dropout_rate": args.dropout_rate,
        "seq_top_k": args.seq_top_k,
        "seq_causal": args.seq_causal,
        "action_num": args.action_num,
        "num_time_buckets": NUM_TIME_BUCKETS if args.use_time_buckets else 0,
        "rank_mixer_mode": args.rank_mixer_mode,
        "use_rope": args.use_rope,
        "rope_base": args.rope_base,
        "emb_skip_threshold": args.emb_skip_threshold,
        "seq_id_threshold": args.seq_id_threshold,
        "use_global_time_features": args.use_global_time_features,
        "global_time_scale": args.global_time_scale,
        "use_global_day_bucket": args.use_global_day_bucket,
        "use_global_seq_len_features": args.use_global_seq_len_features,
        "use_dense_group_projector": args.use_dense_group_projector,
        "use_dense_stat_log1p": args.use_dense_stat_log1p,
        "use_missing_indicators": args.use_missing_indicators,
        "use_seq_recency_gate": args.use_seq_recency_gate,
        "use_seq_time_features_12": args.use_seq_time_features_12,
        "use_seq_position_embedding": args.use_seq_position_embedding,
        "use_seq_position_gate": args.use_seq_position_gate,
        "use_seq_content_time_pos_gate": args.use_seq_content_time_pos_gate,
        "seq_position_max_len": args.seq_position_max_len,
        "seq_position_bucket_mode": args.seq_position_bucket_mode,
        "use_hstu_u_gate": args.use_hstu_u_gate,
        "use_rankmixer_token_gate": args.use_rankmixer_token_gate,
        "use_final_ns_residual": args.use_final_ns_residual,
        "use_target_din_branch": args.use_target_din_branch,
        "use_raw_seq_din": args.use_raw_seq_din,
        "ns_fid_order_mode": args.ns_fid_order_mode,
        "ns_fid_order_seed": args.ns_fid_order_seed,
        "use_shared_block_loop": args.use_shared_block_loop,
        "loop_num_loops": args.loop_num_loops,
        "ns_tokenizer_type": args.ns_tokenizer_type,
        "user_ns_tokens": args.user_ns_tokens,
        "item_ns_tokens": args.item_ns_tokens,
        "use_attr_hit_features": args.use_attr_hit_features,
        "use_ue_pair_fusion": args.use_ue_pair_fusion,
        "user_int_schema_entries": list(pcvr_dataset.user_int_schema.entries),
    }

    model = PCVRHyFormer(**model_args).to(args.device)

    # Log model sizing info.
    num_sequences = len(pcvr_dataset.seq_domains)
    num_ns = model.num_ns
    T = args.num_queries * num_sequences + num_ns
    logging.info(f"PCVRHyFormer model created: num_ns={num_ns}, T={T}, d_model={args.d_model}, rank_mixer_mode={args.rank_mixer_mode}")
    logging.info(f"User NS groups: {user_ns_groups}")
    logging.info(f"Item NS groups: {item_ns_groups}")
    total_params = sum(p.numel() for p in model.parameters())
    logging.info(f"Total parameters: {total_params:,}")

    # ---- Training ----
    early_stopping = EarlyStopping(
        checkpoint_path=os.path.join(args.ckpt_dir, "placeholder", "model.pt"),
        patience=args.patience,
        label='model',
    )

    ckpt_params = {
        "layer": args.num_hyformer_blocks,
        "head": args.num_heads,
        "hidden": args.d_model,
    }

    trainer = PCVRHyFormerRankingTrainer(
        model=model,
        train_loader=train_loader,
        valid_loader=valid_loader,
        lr=args.lr,
        num_epochs=args.num_epochs,
        device=args.device,
        save_dir=args.ckpt_dir,
        early_stopping=early_stopping,
        loss_type=args.loss_type,
        focal_alpha=args.focal_alpha,
        focal_gamma=args.focal_gamma,
        lr_scheduler=args.lr_scheduler,
        lr_warmup_ratio=args.lr_warmup_ratio,
        sparse_lr=args.sparse_lr,
        sparse_weight_decay=args.sparse_weight_decay,
        reinit_sparse_after_epoch=args.reinit_sparse_after_epoch,
        reinit_cardinality_threshold=args.reinit_cardinality_threshold,
        ckpt_params=ckpt_params,
        writer=writer,
        schema_path=schema_path,
        ns_groups_path=args.ns_groups_json if args.ns_groups_json and os.path.exists(args.ns_groups_json) else None,
        eval_every_n_steps=args.eval_every_n_steps,
        log_every_n_steps=args.log_every_n_steps,
        train_config=vars(args),
        use_amp=args.use_amp,
        amp_dtype=args.amp_dtype,
        use_compile=args.use_compile,
        compile_mode=args.compile_mode,
        use_pairwise_ranking_loss=args.use_pairwise_ranking_loss,
        pairwise_ranking_weight=args.pairwise_ranking_weight,
        pairwise_ranking_margin=args.pairwise_ranking_margin,
        pairwise_ranking_num_pairs=args.pairwise_ranking_num_pairs,
        loop_aux_loss_weight=args.loop_aux_loss_weight,
        use_ema=args.use_ema,
        ema_decay=args.ema_decay,
        ema_start_step=args.ema_start_step,
        use_swa=args.use_swa,
        swa_start_step=args.swa_start_step,
        swa_freq=args.swa_freq,
    )

    trainer.train()
    writer.close()

    logging.info("Training complete!")


if __name__ == "__main__":
    main()
