"""Backend-free training helpers and shared CLI configuration for MolBakery.

This module intentionally avoids importing `mlx` or `torch` so both the MLX
(`train_model.py`) and PyTorch (`train_torch.py`) trainers and the `train.py`
dispatcher can share identical argument parsing, deterministic batching,
evaluation window collection, learning-rate scheduling, run-directory
management, and CSV/JSON logging.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import time
from datetime import timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import yaml

from molbakery.backends import REQUIRED_METADATA_KEYS, parse_model_metadata

REQUIRED_MODEL_CONFIG_KEYS = REQUIRED_METADATA_KEYS
TRAINING_LOG_COLUMNS = ("iteration", "type", "loss")
_VALID_BACKENDS = ("auto", "mlx", "torch")
_RUN_DIR_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})_([0-9]+)$")


def load_config(config_path):
    """Load a YAML training config file as a mapping."""
    with open(config_path, "r") as f:
        try:
            config = yaml.safe_load(f)
        except yaml.YAMLError as exc:
            raise ValueError(f"Failed to parse YAML config {config_path}: {exc}") from exc
    if config is None:
        return {}
    if not isinstance(config, dict):
        raise ValueError(f"Config file {config_path} must contain a YAML mapping, got {type(config).__name__}")
    return config


def build_train_arg_parser(
    *,
    include_backend: bool = False,
    description: str = "Train a decoder-only Transformer LM with MLX.",
) -> argparse.ArgumentParser:
    """Construct the shared MolBakery training CLI argument parser."""
    parser = argparse.ArgumentParser(description=description)

    # grouped so --help reads by topic
    setup = parser.add_argument_group("setup")
    # load arguments from config.yaml
    setup.add_argument("--config", type=str, default=None, help="Path to config.yaml file.")
    if include_backend:
        setup.add_argument(
            "--backend",
            choices=["auto", "mlx", "torch"],
            default="auto",
            help="Training backend (auto prefers MLX when installed, otherwise PyTorch).",
        )
    setup.add_argument(
        "--gpu",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use the GPU (Metal on Mac, CUDA on Linux). --no-gpu forces the CPU.",
    )
    setup.add_argument(
        "--model_dir",
        type=str,
        default=None,
        help="Folder with tokens.json and the train/valid/test files.",
    )
    setup.add_argument("--seed", type=int, default=42, help="Set random seed.")

    model_args = parser.add_argument_group("model")
    model_args.add_argument("--context_size", type=int, default=256, help="Set context size of the model.")
    model_args.add_argument("--num_layers", type=int, default=12, help="Number of Transformer blocks.")
    model_args.add_argument("--dim", type=int, default=1024, help="Dimensionality of embeddings and hidden layers.")
    model_args.add_argument(
        "--num_heads",
        type=int,
        default=16,
        help="Number of heads used for multi-head attention.",
    )

    training = parser.add_argument_group("training")
    training.add_argument("--batch_size", type=int, default=2, help="Minibatch size.")
    training.add_argument(
        "--grad_accum",
        type=int,
        default=1,
        help="Batches per update (gradient accumulation). Effective batch = batch_size x X.",
    )
    training.add_argument("--num_iters", type=int, default=100000, help="Iterations to train for.")
    training.add_argument(
        "--epochs",
        type=float,
        default=None,
        help="Passes over the entire training set; If used, will override the --num_iters flag.",
    )
    training.add_argument("--learning_rate", type=float, default=3e-4, help="AdamW learning rate.")
    training.add_argument("--weight_decay", type=float, default=0.1, help="Set the AdamW weight decay.")
    training.add_argument("--lr_warmup", type=int, default=200, help="LR linear warmup iterations.")
    training.add_argument(
        "--dtype",
        choices=["bfloat16", "float32"],
        default="bfloat16",
        help="Set model precision. Weights and optimizer will stay fp32.",
    )
    training.add_argument(
        "--grad_checkpoint",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Gradient checkpointing: recompute activations in backward to save memory.",
    )
    training.add_argument(
        "--max_train_tokens",
        type=int,
        default=None,
        help="Maximum number of training tokens to use.",
    )

    evaluation = parser.add_argument_group("evaluation")
    evaluation.add_argument(
        "--steps_per_report",
        type=int,
        default=10,
        help="Number of training steps between loss reporting.",
    )
    evaluation.add_argument(
        "--steps_per_eval",
        type=int,
        default=250,
        help="Number of training steps between validations.",
    )
    evaluation.add_argument("--max_eval_batches", type=int, default=200, help="Number of batches per validation.")
    evaluation.add_argument("--max_test_batches", type=int, default=5000, help="Number of batches for final testing.")
    evaluation.add_argument(
        "--eval_test",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Evaluate on the test set after training.",
    )
    evaluation.add_argument(
        "--patience",
        type=int,
        default=None,
        help="Stop after X validations without improvement. Example: --patience 5",
    )

    saving = parser.add_argument_group("saving / resume")
    saving.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Folder for training run outputs (YYYY-MM-DD_<n>). Defaults to <model_dir>/outputs.",
    )
    saving.add_argument(
        "--checkpoint_interval",
        type=int,
        default=None,
        help="Save a checkpoint every N iterations. Example: --checkpoint_interval 10000",
    )
    saving.add_argument(
        "--checkpoint_dir",
        type=str,
        default=None,
        help="Folder for training checkpoints. Defaults to <run folder>/checkpoints.",
    )
    saving.add_argument("--max_checkpoints", type=int, default=1, help="Keep only the last X checkpoints on disk.")
    saving.add_argument(
        "--finetune_from",
        type=str,
        default=None,
        help="Filepath to a trained model (.safetensors) to fine-tune from. "
             "Architecture is taken from that file, so the config does not repeat it. "
             "Not compatible with --resume_training.",
    )
    saving.add_argument(
        "--resume_training",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Resume from the latest checkpoint in checkpoint_dir. "
             "Continues writing into the newest run folder.",
    )

    return parser


def parse_train_args(
    argv=None,
    *,
    include_backend: bool = False,
    description: str = "Train a decoder-only Transformer LM with MLX.",
) -> argparse.Namespace:
    """Parse and validate training CLI args with `CLI > YAML > default` precedence."""
    parser = build_train_arg_parser(include_backend=include_backend, description=description)

    # config.yaml values become the defaults, so command-line flags override them (CLI > yaml > hard-coded)
    # string defaults like "3e-4" are converted by each argument's type
    known_args = parser.parse_known_args(argv)[0]
    config_path = known_args.config
    if config_path is None:
        print("No config path given. Running default arguments.")
    else:
        if not os.path.exists(config_path):
            parser.error(f"Config file not found: {config_path}")
        try:
            config = dict(load_config(config_path))
        except ValueError as e:
            parser.error(str(e))
        # Allow shared `backend:` key in YAML configs across both direct trainers and `molbakery-train`
        allowed_keys = set(vars(known_args)) | {"backend"}
        unknown = set(config) - allowed_keys
        if unknown:
            parser.error(f"Unknown keys in {config_path}: {sorted(unknown, key=str)}")
        if "backend" in config:
            raw_backend = config["backend"]
            if not isinstance(raw_backend, str) or raw_backend.strip().lower() not in _VALID_BACKENDS:
                parser.error(f"backend in {config_path} must be one of {_VALID_BACKENDS}, got {raw_backend!r}")
            if include_backend:
                config["backend"] = raw_backend.strip().lower()
            else:
                config.pop("backend")
        parser.set_defaults(**config)
        print("Config file loaded!")

    args = parser.parse_args(argv)

    def _check_int(name: str, val, *, allow_none: bool = False) -> None:
        if val is None and allow_none:
            return
        if isinstance(val, bool) or not isinstance(val, int):
            parser.error(f"--{name} must be an integer, got {val!r}")

    def _check_finite_float(name: str, val, *, allow_none: bool = False) -> None:
        if val is None and allow_none:
            return
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
            parser.error(f"--{name} must be a finite number, got {val!r}")

    def _check_bool(name: str, val) -> None:
        if not isinstance(val, bool):
            parser.error(f"--{name} must be a boolean, got {val!r}")

    if args.dtype not in ("bfloat16", "float32"):
        parser.error(f"--dtype must be one of ('bfloat16', 'float32'), got {args.dtype!r}")
    if include_backend and (not isinstance(args.backend, str) or args.backend not in _VALID_BACKENDS):
        parser.error(f"--backend must be one of {_VALID_BACKENDS}, got {args.backend!r}")

    for flag in ("gpu", "grad_checkpoint", "eval_test", "resume_training"):
        _check_bool(flag, getattr(args, flag))

    for flag in (
        "seed",
        "context_size",
        "num_layers",
        "dim",
        "num_heads",
        "batch_size",
        "grad_accum",
        "lr_warmup",
        "steps_per_report",
        "steps_per_eval",
    ):
        _check_int(flag, getattr(args, flag))

    for flag in (
        "max_train_tokens",
        "max_eval_batches",
        "max_test_batches",
        "patience",
        "checkpoint_interval",
        "max_checkpoints",
    ):
        _check_int(flag, getattr(args, flag), allow_none=True)

    _check_finite_float("epochs", args.epochs, allow_none=True)
    _check_int("num_iters", args.num_iters, allow_none=(args.epochs is not None))
    _check_finite_float("learning_rate", args.learning_rate)
    _check_finite_float("weight_decay", args.weight_decay)

    if args.seed < 0:
        parser.error("--seed must be at least 0")
    if args.context_size < 1:
        parser.error("--context_size must be at least 1")
    if args.num_layers < 1:
        parser.error("--num_layers must be at least 1")
    if args.dim < 1:
        parser.error("--dim must be at least 1")
    if args.num_heads < 1:
        parser.error("--num_heads must be at least 1")
    if args.dim % args.num_heads != 0:
        parser.error(f"--dim ({args.dim}) must be divisible by --num_heads ({args.num_heads})")
    if (args.dim // args.num_heads) % 2 != 0:
        parser.error(f"head dimension (--dim // --num_heads = {args.dim // args.num_heads}) must be even for RoPE")
    if args.batch_size < 1:
        parser.error("--batch_size must be at least 1")
    if args.grad_accum < 1:
        parser.error("--grad_accum must be at least 1")
    if args.epochs is None and args.num_iters < 1:
        parser.error("--num_iters must be at least 1")
    if args.epochs is not None and args.epochs <= 0:
        parser.error("--epochs must be greater than 0")
    if args.learning_rate <= 0:
        parser.error("--learning_rate must be greater than 0")
    if args.weight_decay < 0:
        parser.error("--weight_decay must be at least 0")
    if args.lr_warmup < 0:
        parser.error("--lr_warmup must be at least 0")
    if args.max_train_tokens is not None and args.max_train_tokens < 1:
        parser.error("--max_train_tokens must be at least 1")
    if args.steps_per_report < 1:
        parser.error("--steps_per_report must be at least 1")
    if args.steps_per_eval < 1:
        parser.error("--steps_per_eval must be at least 1")
    if args.max_eval_batches is not None and args.max_eval_batches < 1:
        parser.error("--max_eval_batches must be at least 1")
    if args.max_test_batches is not None and args.max_test_batches < 1:
        parser.error("--max_test_batches must be at least 1")
    if args.patience is not None and args.patience < 1:
        parser.error("--patience must be at least 1")
    if args.checkpoint_interval is not None and args.checkpoint_interval < 1:
        parser.error("--checkpoint_interval must be at least 1")
    if args.max_checkpoints is not None and args.max_checkpoints < 1:
        parser.error("--max_checkpoints must be at least 1")
    if args.finetune_from and args.resume_training:
        parser.error(
            "--finetune_from starts a new run from pretrained weights; --resume_training "
            "continues an existing one. Pass only one."
        )

    return args


def collect_eval_windows(
    dataset,
    context_size: int,
    start_id: int,
    max_samples: Optional[int] = None,
    *,
    desc: str = "Validation",
) -> tuple[np.ndarray, np.ndarray]:
    """Collect deterministic ``<START>``-snapped evaluation window starts from ``dataset``.

    Expands the scanned prefix until at least ``max_samples`` unique snapped windows are
    found (or the entire dataset is scanned). Raises ``ValueError`` if the dataset is shorter
    than ``context_size + 1`` or contains zero ``<START>``-aligned windows.
    """
    window_size = context_size + 1
    total_len = len(dataset)
    if total_len < window_size:
        raise ValueError(f"{desc} set has {total_len} tokens, needs at least {window_size}.")

    data = dataset if isinstance(dataset, np.ndarray) else dataset.data
    scan_end = total_len if max_samples is None else min(total_len, max_samples * context_size + window_size)

    while True:
        head = data[:scan_end]  # memmap view, no copy
        last_start = len(head) - window_size
        starts = np.flatnonzero(head[: last_start + 1] == start_id)
        if len(starts) > 0:
            grid = np.arange(0, last_start + 1, context_size)
            snapped = np.searchsorted(starts, grid)
            window_starts = np.unique(starts[snapped[snapped < len(starts)]])
        else:
            window_starts = np.empty(0, dtype=np.int64)

        if max_samples is None or len(window_starts) >= max_samples or scan_end >= total_len:
            break
        scan_end = min(total_len, scan_end * 2)

    if len(window_starts) == 0:
        raise ValueError(f"{desc} set has no <START> tokens; evaluation windows cannot be aligned.")

    return head, window_starts


def iterate_batches_np(
    batch_size,
    context_size,
    dataset,
    start_id,
    rank=0,
    world_size=1,
    seed=0,
    *,
    chunk_size: int = 10_000_000,
):
    """Iterate over a memory-mapped token dataset, yielding NumPy int32 arrays.

    :param batch_size:
        Either a per-rank sequence of minibatch sizes (e.g. ``[2, 2]``) or a single ``int``
        (expanded to ``[batch_size] * world_size``).
    :param context_size:
        Context size in tokens of the model. Each yielded array has shape
        ``(local_batch_size, context_size + 1)``.
    :param dataset:
        Training dataset (an object exposing ``.data`` and ``__len__``, such as
        ``molbakery.dataset.Load``, or a 1-D NumPy array/memmap).
    :param start_id:
        Token id of ``<START>``. Windows are snapped forward to these so each window
        begins at a molecule (#28).
    :param rank:
        This worker's rank in ``[0, world_size)``.
    :param world_size:
        Total number of distributed workers.
    :param seed:
        Data order seed. Must be the same on every rank.
    :param chunk_size:
        Number of owned token start positions per RAM chunk (default 10M).
    """
    if isinstance(batch_size, (int, np.integer)) and not isinstance(batch_size, bool):
        batch_sizes = [int(batch_size)] * world_size
    else:
        batch_sizes = [int(b) for b in batch_size]

    # calculate batch sizes for distributed workstations
    total_batch_size = sum(batch_sizes)
    my_batch_size = batch_sizes[rank]
    my_offset = sum(batch_sizes[:rank])

    data = dataset if isinstance(dataset, np.ndarray) else dataset.data
    total_tokens = len(dataset)
    window_size = context_size + 1  # Model expects context + 1 to slice x and y

    if total_tokens <= window_size:
        raise ValueError(f"Training set has {total_tokens} tokens, needs more than {window_size}.")

    chunk_starts = np.arange(0, total_tokens, chunk_size)
    epoch = 0

    while True:
        yielded = False  # a full pass that yields nothing would spin forever (#48)
        # IMPORTANT: every World MUST have the exact same shuffle order, or they will overlap data
        # Seeding will keep all World in sync
        for chunk_start in np.random.default_rng((seed, epoch)).permutation(chunk_starts):
            # 1. Each chunk owns half-open start positions [chunk_start, owned_end),
            #    reading the lookahead tail needed for windows starting up to owned_end - 1.
            owned_end = min(int(chunk_start) + chunk_size, total_tokens)
            read_end = min(owned_end - 1 + window_size, total_tokens)
            ram_chunk = np.array(data[chunk_start:read_end])

            # 2. Window starts for this chunk: max_start is inclusive and strictly < chunk_size
            #    so the boundary index chunk_start + chunk_size belongs exclusively to the next chunk.
            max_start = min(chunk_size - 1, len(ram_chunk) - window_size)
            if max_start < 0:
                continue  # tail chunk shorter than one window

            # Snap the fixed grid forward onto <START> tokens
            starts = np.flatnonzero(ram_chunk[: max_start + 1] == start_id)
            if len(starts) == 0:
                continue  # no molecule begins in this chunk
            grid = np.arange(0, max_start + 1, context_size)
            snapped = np.searchsorted(starts, grid)
            indices = np.unique(starts[snapped[snapped < len(starts)]])
            np.random.default_rng((seed, epoch, chunk_start)).shuffle(indices)

            # 3. DISTRIBUTED YIELD: Split indices asymmetrically across the World
            step_size = total_batch_size

            for i in range(0, len(indices) - step_size + 1, step_size):
                my_start_idx = i + my_offset
                batch_indices = indices[my_start_idx : my_start_idx + my_batch_size]

                # Stack sequences
                batch_np = np.stack([ram_chunk[idx : idx + window_size] for idx in batch_indices])

                yielded = True
                yield batch_np.astype(np.int32)

        # A pass with no batches means the next one is identical: raise instead of spinning.
        if not yielded:
            raise ValueError(
                f"No training windows in a full pass over {total_tokens:,} tokens. Either the data "
                f"has no <START> tokens (check the .bin was written with <START>/<END> framing), or "
                f"every chunk yields fewer windows than one global batch ({total_batch_size}); "
                f"lower batch_size for a dataset this small."
            )

        # 4. All chunks used: next epoch
        epoch += 1


def compute_lr(step: int, learning_rate: float, num_iters: int, lr_warmup: int) -> float:
    """Linear warmup to ``learning_rate``, then cosine decay to 10% by ``num_iters``.

    Matches ``train_model.build_lr_schedule`` (MLX ``join_schedules`` + ``linear_schedule`` +
    ``cosine_decay``) at every step, including ``lr_warmup == 0`` and ``num_iters <= lr_warmup``.
    """
    if lr_warmup < 0:
        raise ValueError(f"lr_warmup must be at least 0, got {lr_warmup}")
    end_lr = learning_rate * 0.1
    if lr_warmup > 0 and step < lr_warmup:
        if step <= 0:
            return 0.0
        return learning_rate * (step / lr_warmup)
    decay_steps = max(1, num_iters - lr_warmup)
    s = min(max(0, step - lr_warmup), decay_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * s / decay_steps))
    return end_lr + (learning_rate - end_lr) * cosine


def early_stopping(val_loss: float, best_val_loss: float, patience: Optional[int] = None, counter: int = 0):
    """
    Trigger early stopping. Early stopping will be based on the validation set.
    :param val_loss: float
        Iteration val_loss.
    :param best_val_loss: float
        The best val_loss at current iteration.
    :param patience: Optional[int]
        Set the number of evaluations model must fail to improve before breaking training.
    :param counter: int
        Set the current patience count.
    :return: (stop, best_val_loss, counter)
    """
    # track val loss
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        counter = 0
    else:
        counter += 1

    if patience is not None and counter >= patience:
        return True, best_val_loss, counter

    return False, best_val_loss, counter


def safe_ppl(loss: float) -> float:
    """Compute exp(loss) without OverflowError when loss diverges."""
    if math.isnan(loss):
        return float("nan")
    if loss > 709.0:
        return float("inf")
    return math.exp(loss)


def prune_training_log(log_path, max_iter: int):
    """
    On resume, drop rows with iteration > max_iter from training_log.csv so a crash
    past the last checkpoint doesn't leave duplicate/non-monotonic rows.
    Rewrites atomically via a temporary file + os.replace.
    """
    log_path = Path(log_path)
    if not log_path.exists():
        return
    with open(log_path, mode="r", newline="") as f:
        rows = list(csv.reader(f))
    if not rows:
        return
    header, data_rows = rows[0], rows[1:]
    kept = []
    for row in data_rows:
        if not row:
            continue
        try:
            it = int(row[0])
        except ValueError:
            kept.append(row)
            continue
        if it <= max_iter:
            kept.append(row)
    tmp_path = log_path.with_suffix(log_path.suffix + ".tmp")
    try:
        with open(tmp_path, mode="w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(kept)
        os.replace(tmp_path, log_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def total_time(start_time) -> str:
    """Elapsed time since start_time, formatted for the end-of-run banner."""
    dt = timedelta(seconds=time.time() - start_time)
    hours, remainder = divmod(dt.seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{dt.days:02} Days {hours:02} Hours {minutes:02} Minutes {seconds:02} Seconds"


def _next_fresh_run_dir(runs_root: Path) -> Path:
    """Pick the next unused ``YYYY-MM-DD_<n>`` directory path under ``runs_root``."""
    today = time.strftime("%Y-%m-%d")
    taken: list[int] = []
    if runs_root.is_dir():
        for d in runs_root.glob(f"{today}_*"):
            if not d.is_dir():
                continue
            m = _RUN_DIR_RE.match(d.name)
            if m is not None and m.group(1) == today:
                taken.append(int(m.group(2)))
    return runs_root / f"{today}_{max(taken, default=0) + 1}"


def _read_args_checkpoint_dir(run_dir: Path) -> Optional[Path]:
    """Read ``checkpoint_dir`` recorded in ``<run_dir>/args.json`` if present."""
    args_path = run_dir / "args.json"
    if not args_path.is_file():
        return None
    try:
        with open(args_path) as f:
            payload = json.load(f)
    except (OSError, ValueError):
        return None
    raw = payload.get("checkpoint_dir")
    if isinstance(raw, str) and raw:
        return Path(raw)
    return None


def resolve_run_dir(
    model_dir,
    resume_training: bool,
    *,
    rank: int = 0,
    create: bool = True,
    checkpoint_dir=None,
    output_dir=None,
) -> tuple[Optional[Path], Optional[Exception]]:
    """Locate the target ``YYYY-MM-DD_<n>`` run folder on resume, or pick the next one on a fresh run.

    Writes runs under ``output_dir`` when supplied, or defaults to ``<model_dir>/outputs/``.
    When ``resume_training=True`` and a custom ``checkpoint_dir`` is supplied, resolves the run
    directory recorded in the latest checkpoint's ``meta.json`` (or matching ``args.json``) instead
    of blindly picking the newest run under ``<model_dir>/outputs/``—preventing a resumed run from
    clobbering a different model's logs and weights.

    Set ``create=False`` to defer directory creation until after preflight validation passes.
    Returns ``(run_dir, resume_err)`` so distributed trainers (MPI / DDP) can defer raising
    ``resume_err`` until their preflight barrier notifies every rank.
    """
    runs_root = Path(output_dir) if output_dir else Path(model_dir) / "outputs"
    if resume_training:
        if rank == 0:
            matched: list[tuple[tuple[str, int], Path]] = []
            if runs_root.is_dir():
                for d in runs_root.iterdir():
                    if not d.is_dir():
                        continue
                    m = _RUN_DIR_RE.match(d.name)
                    if m is not None:
                        matched.append(((m.group(1), int(m.group(2))), d))

            if checkpoint_dir is not None:
                ckpt_dir_path = Path(checkpoint_dir)
                ckpt_dir_resolved = ckpt_dir_path.resolve()

                # 1. Prefer the exact run_dir recorded inside the latest complete checkpoint's meta.json
                ckpts = _iter_numeric_checkpoints(ckpt_dir_path, require_meta=True)
                if ckpts:
                    try:
                        with open(ckpts[-1] / "meta.json") as f:
                            meta = json.load(f)
                    except (OSError, ValueError):
                        meta = {}
                    recorded = meta.get("run_dir")
                    if isinstance(recorded, str) and recorded:
                        rec_path = Path(recorded)
                        if rec_path.is_dir():
                            return rec_path, None
                        relocated = runs_root / rec_path.name
                        if relocated.is_dir():
                            return relocated, None

                # 2. If checkpoint_dir lives inside a YYYY-MM-DD_<n> run dir (e.g. <run_dir>/checkpoints)
                parent = ckpt_dir_path.parent
                if parent.is_dir() and _RUN_DIR_RE.match(parent.name):
                    return parent, None

                # 3. Legacy checkpoints without meta["run_dir"]: match by args.json checkpoint_dir
                ordered_runs = [d for _, d in sorted(matched, key=lambda item: item[0], reverse=True)]
                for cand in ordered_runs:
                    cand_ckpt = _read_args_checkpoint_dir(cand)
                    if cand_ckpt is not None and cand_ckpt.resolve() == ckpt_dir_resolved:
                        return cand, None

                # 4. Never clobber an unrelated run whose args.json points to a different checkpoint_dir
                if ordered_runs:
                    newest = ordered_runs[0]
                    newest_ckpt = _read_args_checkpoint_dir(newest)
                    if newest_ckpt is None or newest_ckpt.resolve() == ckpt_dir_resolved:
                        return newest, None
                    new_run = _next_fresh_run_dir(runs_root)
                    if create:
                        new_run.mkdir(parents=True)
                    return new_run, None

                if ckpts:
                    new_run = _next_fresh_run_dir(runs_root)
                    if create:
                        new_run.mkdir(parents=True)
                    return new_run, None

                return None, FileNotFoundError(
                    f"--resume_training: no complete checkpoint in {ckpt_dir_path}"
                )

            if not matched:
                return None, FileNotFoundError(f"--resume_training: no run folder in {runs_root}")
            _, run_dir = max(matched, key=lambda item: item[0])
            return run_dir, None
        return runs_root, None  # other ranks don't touch the drive; their run_dir is unused

    run_dir = _next_fresh_run_dir(runs_root)
    if rank == 0 and create:
        run_dir.mkdir(parents=True)
    return run_dir, None


def atomic_write_json(path, payload) -> Path:
    """Atomically write JSON to ``path`` via a sibling ``.partial`` file + ``os.replace``."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = out_path.with_suffix(out_path.suffix + ".partial")
    try:
        with open(partial_path, "w") as f:
            json.dump(payload, f, indent=2, default=str)
        os.replace(partial_path, out_path)
    except BaseException:
        partial_path.unlink(missing_ok=True)
        raise
    return out_path


def copy_tokenizer_to_run_dir(token_path, run_dir) -> Path:
    """Copy ``tokens.json`` into ``<run_dir>/tokens.json`` so saved weights are self-contained."""
    src = Path(token_path)
    dest = Path(run_dir) / src.name
    if src.resolve() != dest.resolve() and not dest.exists():
        shutil.copy2(src, dest)
    return dest


def _iter_numeric_checkpoints(checkpoint_dir: Path, *, require_meta: bool = False) -> list[Path]:
    """Return numeric ``ckpt_<N>`` directories sorted ascending by iteration number."""
    ckpt_dir = Path(checkpoint_dir)
    if not ckpt_dir.is_dir():
        return []
    ckpts = [
        p
        for p in ckpt_dir.glob("ckpt_*")
        if p.is_dir()
        and p.name.startswith("ckpt_")
        and p.name[5:].isascii()
        and p.name[5:].isdigit()
        and (not require_meta or (p / "meta.json").is_file())
    ]
    return sorted(ckpts, key=lambda p: int(p.name[5:]))


def find_latest_checkpoint(checkpoint_dir) -> Path:
    """Locate the highest-iteration complete ``ckpt_<N>`` directory (containing ``meta.json``)."""
    ckpt_dir = Path(checkpoint_dir)
    ckpts = _iter_numeric_checkpoints(ckpt_dir, require_meta=True)
    if not ckpts:
        raise FileNotFoundError(f"--resume_training: no complete checkpoint in {ckpt_dir}")
    return ckpts[-1]


def prune_old_checkpoints(
    checkpoint_dir,
    max_checkpoints: Optional[int],
    *,
    keep_path=None,
) -> list[Path]:
    """Remove oldest numeric ``ckpt_<N>`` directories beyond ``max_checkpoints``."""
    if max_checkpoints is None:
        return []
    if max_checkpoints < 1:
        raise ValueError(f"max_checkpoints must be at least 1, got {max_checkpoints}")
    ckpt_dir = Path(checkpoint_dir)
    keep_resolved = Path(keep_path).resolve() if keep_path is not None else None
    others = [
        p
        for p in _iter_numeric_checkpoints(ckpt_dir, require_meta=False)
        if keep_resolved is None or p.resolve() != keep_resolved
    ]
    n_keep_others = max_checkpoints - (1 if keep_resolved is not None else 0)
    to_delete = others[: max(0, len(others) - n_keep_others)]
    for old in to_delete:
        shutil.rmtree(old)
    return to_delete


def validate_safetensors_metadata(
    config: Optional[dict],
    source_path,
    expected_vocab_size: Optional[int] = None,
    expected_arch: Optional[dict] = None,
    *,
    mode: str = "--finetune_from",
) -> dict[str, int]:
    """Validate `.safetensors` architecture metadata header and return parsed integer architecture fields."""
    if not config:
        if mode == "--resume_training":
            raise ValueError(f"Checkpoint {source_path} has no architecture metadata header.")
        raise ValueError(
            f"No model config in {source_path}; {mode} needs a model saved with the "
            f"architecture header (#16). Older files are not supported."
        )
    missing_meta = [k for k in REQUIRED_MODEL_CONFIG_KEYS if k not in config]
    if missing_meta:
        raise ValueError(f"Incomplete model config in {source_path}; missing header key(s): {missing_meta}")

    num_layers, dim, num_heads, context_size = parse_model_metadata(config, source_path)
    parsed = {
        "vocab_size": int(config["vocab_size"]),
        "num_layers": num_layers,
        "dim": dim,
        "num_heads": num_heads,
        "context_size": context_size,
    }

    if expected_vocab_size is not None and parsed["vocab_size"] != int(expected_vocab_size):
        raise ValueError(
            f"{mode} vocab mismatch: {source_path} was trained with "
            f"{parsed['vocab_size']} tokens, this run's tokens.json has "
            f"{expected_vocab_size}. Fine-tuning data must use the base model's tokens.json."
        )

    if expected_arch is not None:
        mismatches = [
            f"{k}: checkpoint={config[k]} vs current={expected_arch[k]}"
            for k in REQUIRED_MODEL_CONFIG_KEYS
            if k in expected_arch and str(config[k]) != str(expected_arch[k])
        ]
        if mismatches:
            raise ValueError(f"{mode} architecture mismatch in {source_path}: {', '.join(mismatches)}")

    return parsed


def format_resume_warnings(meta: dict, current_run: dict) -> list[str]:
    """Return warning lines for training settings that changed between a checkpoint and the resumed run."""
    return [
        f"WARNING: {k} was {meta.get(k)} in the checkpoint, now {v} "
        f"(data order / LR schedule won't continue exactly)"
        for k, v in current_run.items()
        if meta.get(k) != v
    ]


def write_args_json(
    run_dir,
    args,
    *,
    resume_training: Optional[bool] = None,
    start_iter: int = 0,
) -> Path:
    """Write run settings to ``args.json`` (or ``args_resume_<start_iter>.json`` on resume)."""
    payload = args if isinstance(args, dict) else vars(args)
    if resume_training is None:
        resume_training = bool(payload.get("resume_training", False))
    args_name = f"args_resume_{start_iter}.json" if resume_training else "args.json"
    return atomic_write_json(Path(run_dir) / args_name, payload)


def init_training_log(log_path) -> Path:
    """Create ``training_log.csv`` with the standard header if it does not already exist."""
    log_path = Path(log_path)
    if not log_path.exists():
        with open(log_path, mode="w", newline="") as f:
            csv.writer(f).writerow(TRAINING_LOG_COLUMNS)
    return log_path


def append_training_log(log_path, iteration: int, log_type: str, loss: float) -> None:
    """Append one ``(iteration, type, loss)`` row to ``training_log.csv``."""
    with open(log_path, mode="a", newline="") as f:
        csv.writer(f).writerow([iteration, log_type, loss])


def prepare_eval_plan(
    dataset,
    context_size: int,
    eval_batch_size: int,
    start_id: int,
    max_batches: Optional[int],
    *,
    rank: int = 0,
    desc: str = "Validation",
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Collect ``<START>``-snapped eval windows and resolve effective batch size and batch count."""
    target_samples = None if max_batches is None else max_batches * eval_batch_size
    head, window_starts = collect_eval_windows(
        dataset, context_size, start_id, max_samples=target_samples, desc=desc
    )
    num_samples = len(window_starts)

    eff_batch_size = min(eval_batch_size, num_samples)
    if rank == 0 and eff_batch_size < eval_batch_size:
        print(
            f"Note: {desc} dataset has only {num_samples} window(s) (< eval_batch_size={eval_batch_size}); "
            f"evaluating with batch size {eff_batch_size}."
        )

    file_max_batches = (num_samples + eff_batch_size - 1) // eff_batch_size
    batches_to_run = file_max_batches if max_batches is None else min(max_batches, file_max_batches)
    if rank == 0 and max_batches is not None and batches_to_run < max_batches:
        print(f"Note: {desc} dataset too small. Capping batches at {batches_to_run}.")

    return head, window_starts, eff_batch_size, batches_to_run


def resolve_run_schedule(
    args,
    train_len: int,
    tokens_per_iter: int,
    *,
    total_params: int,
    non_embedding_params: int,
    log_fn=print,
) -> int:
    """Log model size, resolve ``--epochs`` overriding ``--num_iters``, and log total run tokens."""
    scale, unit = (1e9, "B") if total_params >= 1e9 else (1e6, "M")
    log_fn(
        f"Training a model with {total_params / scale:.3f} {unit} parameters "
        f"({non_embedding_params / scale:.3f} {unit} non-embedding)"
    )

    iters_per_epoch = train_len // tokens_per_iter
    if args.epochs is not None:
        if iters_per_epoch == 0:
            raise ValueError(
                f"Training set ({train_len:,} tokens) is smaller than one iteration "
                f"({tokens_per_iter:,} tokens); use --num_iters instead of --epochs"
            )
        args.num_iters = max(1, int(args.epochs * iters_per_epoch))

    run_tokens = args.num_iters * tokens_per_iter
    epoch_pct = run_tokens / train_len * 100 if train_len else 0.0
    if args.epochs is not None:
        log_fn(
            f"Training run: {args.epochs:g} {'epoch' if args.epochs == 1 else 'epochs'} = "
            f"{args.num_iters:,} iterations = {run_tokens:,} tokens ({epoch_pct:.5g}% of one epoch)"
        )
    else:
        log_fn(
            f"Training run: {args.num_iters:,} iterations = {run_tokens:,} tokens "
            f"({epoch_pct:.5g}% of one training dataset)"
        )
    return args.num_iters


def build_checkpoint_meta(
    *,
    iteration: int,
    total_global_tokens: int,
    best_val_loss: float,
    patience_counter: int,
    seed: int,
    global_batch_sizes: list[int],
    context_size: int,
    num_iters: int,
    grad_accum: int,
    run_dir,
) -> dict:
    """Build the standardized checkpoint ``meta.json`` payload shared by MLX and PyTorch trainers."""
    return {
        "iteration": iteration,
        "total_global_tokens": total_global_tokens,
        "best_val_loss": best_val_loss,
        "patience_counter": patience_counter,
        "seed": seed,
        "global_batch_sizes": global_batch_sizes,
        "context_size": context_size,
        "num_iters": num_iters,
        "grad_accum": grad_accum,
        "run_dir": str(run_dir),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def print_completion_banner(
    start_time: float,
    *,
    rank: int = 0,
    world_size: int = 1,
    resumed: bool = False,
) -> None:
    """Print the end-of-run duration banner."""
    who = f"Rank {rank}: Training complete!" if world_size > 1 else "Training complete!"
    session = " (this session)" if resumed else ""
    print(
        "------------------------",
        f"\n{who}",
        f"\nStarted:  {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(start_time))}",
        f"\nFinished: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"\nTotal Duration{session}: {total_time(start_time)}",
        "\n------------------------",
    )
