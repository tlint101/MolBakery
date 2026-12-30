"""PyTorch trainer for MolBakery SAFE Transformer language models.

Supports single-device CUDA / MPS / CPU training and multi-GPU / multi-process
DistributedDataParallel (`torchrun`), while producing 100% portable `.safetensors`
weights (flat fp32 `3 + 12*L` layout + 5-key architecture metadata) compatible
with both MLX (`train_model.py` / `MolBakery(backend="mlx")`) and PyTorch
(`MolBakery(backend="torch")`).

This module intentionally imports ZERO `mlx` modules.
"""

from __future__ import annotations

import contextlib
import json
import os
import random
import time
import warnings
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from tokenizers import Tokenizer
from tqdm import tqdm

from molbakery.backends.torch import Transformer, _is_mps_available, resolve_device
from molbakery.dataset import Load
from molbakery.train_common import (
    REQUIRED_MODEL_CONFIG_KEYS,
    append_training_log,
    atomic_write_json,
    build_checkpoint_meta,
    compute_lr,
    copy_tokenizer_to_run_dir,
    early_stopping,
    find_latest_checkpoint,
    format_resume_warnings,
    init_training_log,
    iterate_batches_np,
    parse_train_args,
    prepare_eval_plan,
    print_completion_banner,
    prune_old_checkpoints,
    prune_training_log,
    resolve_run_dir,
    resolve_run_schedule,
    safe_ppl,
    total_time,
    validate_safetensors_metadata,
    write_args_json,
)

try:
    from safetensors import safe_open
    from safetensors.torch import save_file as save_safetensors
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "PyTorch training requires 'safetensors'. Install it with `pip install \"molbakery[torch]\"`."
    ) from exc


def _resolve_bf16_support(device_type: str, requested_dtype: str, log_fn=print) -> bool:
    """Return whether bfloat16 autocast should be enabled on `device_type`, warning cleanly if unsupported."""
    if requested_dtype != "bfloat16":
        return False
    if device_type == "cuda" and not torch.cuda.is_bf16_supported():
        log_fn("Warning: CUDA device does not support bfloat16; falling back to float32.")
        return False
    if hasattr(torch.amp, "is_autocast_available") and not torch.amp.is_autocast_available(device_type):
        log_fn(f"Warning: bfloat16 autocast is not supported on {device_type}; falling back to float32.")
        return False
    # Verify bfloat16 specifically is supported on this device/PyTorch build (e.g. MPS on PyTorch 2.2-2.5)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            probe = torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=True)
        if not getattr(probe, "_enabled", True):
            log_fn(f"Warning: bfloat16 autocast is not supported on {device_type}; falling back to float32.")
            return False
    except RuntimeError:
        log_fn(f"Warning: bfloat16 autocast is not supported on {device_type}; falling back to float32.")
        return False
    return True


def loss_fn(
    model,
    inputs: torch.Tensor,
    reduction: str = "mean",
    *,
    use_bf16: bool = False,
    device_type: str = "cpu",
) -> torch.Tensor:
    """Compute next-token cross-entropy loss with fp32 logits (matching `train_model.loss_fn`)."""
    x, y = inputs[..., :-1], inputs[..., 1:]
    autocast_ctx = (
        torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16)
        if use_bf16
        else contextlib.nullcontext()
    )
    with autocast_ctx:
        logits = model(x)
    logits_f32 = logits.float()
    return F.cross_entropy(
        logits_f32.reshape(-1, logits_f32.size(-1)),
        y.reshape(-1),
        reduction=reduction,
    )


def eval_fn(
    model: Transformer,
    dataset,
    context_size: int,
    eval_batch_size: int,
    start_id: int,
    max_batches: Optional[int] = 200,
    rank: int = 0,
    world_size: int = 1,
    desc: str = "Validation",
    *,
    device: Optional[torch.device] = None,
    use_bf16: bool = False,
) -> float:
    """Compute average cross-entropy loss per token on validation/test data.

    Uses the exact same deterministic `<START>`-snapped window selection as
    `train_model.eval_fn` and all-reduces loss/token totals across DDP ranks so
    every rank returns the identical validation loss.
    """
    window_size = context_size + 1
    head, window_starts, eff_batch_size, batches_to_run = prepare_eval_plan(
        dataset, context_size, eval_batch_size, start_id, max_batches, rank=rank, desc=desc
    )

    if device is None:
        device = model.embedding.weight.device
    device_type = device.type

    was_training = model.training
    model.eval()
    rank_loss = 0.0
    rank_tokens = 0
    try:
        with torch.inference_mode():
            for batch_idx in tqdm(range(rank, batches_to_run, world_size), desc=desc, disable=rank != 0):
                batch_starts = window_starts[batch_idx * eff_batch_size : (batch_idx + 1) * eff_batch_size]
                batch_np = np.stack([head[i : i + window_size] for i in batch_starts]).astype(np.int64)
                inputs = torch.from_numpy(batch_np).to(device=device, dtype=torch.long)
                batch_loss = loss_fn(model, inputs, reduction="sum", use_bf16=use_bf16, device_type=device_type)
                rank_loss += float(batch_loss.item())
                rank_tokens += int(inputs.shape[0]) * context_size
    finally:
        if was_training:
            model.train()

    if world_size > 1:
        totals = torch.tensor([rank_loss, float(rank_tokens)], dtype=torch.float64, device=device)
        dist.all_reduce(totals, op=dist.ReduceOp.SUM)
        total_loss = float(totals[0].item())
        total_tokens = int(round(totals[1].item()))
        if total_tokens == 0:
            raise ValueError(f"{desc} evaluated 0 tokens (max_batches={max_batches}).")
        return total_loss / total_tokens

    if rank_tokens == 0:
        raise ValueError(f"{desc} evaluated 0 tokens (max_batches={max_batches}).")
    return rank_loss / rank_tokens


def save_portable_weights(model: Transformer, save_path: str | Path, model_config: dict[str, str]) -> Path:
    """Atomically save unwrapped Transformer fp32 CPU weights + 5-key architecture metadata to `.safetensors`."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        k: v.detach().to(device="cpu", dtype=torch.float32).contiguous()
        for k, v in model.state_dict().items()
    }
    expected_keys = 3 + 12 * len(model.layers)
    if len(state) != expected_keys:
        raise RuntimeError(
            f"Expected {expected_keys} safetensors keys for {len(model.layers)} layers, got {len(state)}"
        )
    metadata = {k: str(model_config[k]) for k in REQUIRED_MODEL_CONFIG_KEYS}
    partial_path = save_path.with_suffix(save_path.suffix + ".partial")
    try:
        save_safetensors(state, str(partial_path), metadata=metadata)
        os.replace(partial_path, save_path)
    except BaseException:
        partial_path.unlink(missing_ok=True)
        raise
    return save_path


def _validate_and_cast_state_dict(
    loaded: dict[str, torch.Tensor],
    model: Transformer,
    source_label: str,
) -> dict[str, torch.Tensor]:
    """Validate exact keys and tensor shapes against `model.state_dict()` and cast leaves to fp32 CPU."""
    expected = model.state_dict()
    expected_keys = set(expected.keys())
    loaded_keys = set(loaded.keys())
    missing = sorted(expected_keys - loaded_keys)
    extra = sorted(loaded_keys - expected_keys)
    if missing or extra:
        details = []
        if missing:
            details.append(f"missing keys ({len(missing)}): {missing}")
        if extra:
            details.append(f"unexpected keys ({len(extra)}): {extra}")
        raise ValueError(f"{source_label}: weight key mismatch ({'; '.join(details)})")

    validated: dict[str, torch.Tensor] = {}
    for k, exp_tensor in expected.items():
        actual = loaded[k]
        if tuple(actual.shape) != tuple(exp_tensor.shape):
            raise ValueError(
                f"{source_label}: shape mismatch for {k!r}: "
                f"expected {tuple(exp_tensor.shape)}, got {tuple(actual.shape)}"
            )
        validated[k] = actual.detach().to(device="cpu", dtype=torch.float32).contiguous()
    return validated


def load_init_weights(init_path: str | Path) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """Load pretrained weights and architecture metadata from a portable `.safetensors` file for `--finetune_from`."""
    init_path = Path(init_path)
    if not init_path.exists():
        raise FileNotFoundError(f"--finetune_from: no such file {init_path}")

    with safe_open(str(init_path), framework="pt", device="cpu") as f:
        config = f.metadata()
        validate_safetensors_metadata(config, init_path, mode="--finetune_from")
        weights = {k: f.get_tensor(k).to(dtype=torch.float32).contiguous() for k in f.keys()}

    return weights, dict(config)


def save_checkpoint(
    model: Transformer,
    optimizer: torch.optim.Optimizer,
    meta: dict,
    checkpoint_dir: str | Path,
    model_config: dict[str, str],
    max_checkpoints: Optional[int] = None,
) -> Path:
    """Save portable fp32 weights (`model.safetensors`), PyTorch `optimizer.pt`, and `meta.json`."""
    if max_checkpoints is not None and max_checkpoints < 1:
        raise ValueError(f"max_checkpoints must be at least 1, got {max_checkpoints}")

    checkpoint_dir = Path(checkpoint_dir)
    ckpt_path = checkpoint_dir / f"ckpt_{meta['iteration']}"
    ckpt_path.mkdir(parents=True, exist_ok=True)

    save_portable_weights(model, ckpt_path / "model.safetensors", model_config)

    opt_path = ckpt_path / "optimizer.pt"
    opt_partial = opt_path.with_suffix(".pt.partial")
    try:
        torch.save(optimizer.state_dict(), opt_partial)
        os.replace(opt_partial, opt_path)
    except BaseException:
        opt_partial.unlink(missing_ok=True)
        raise

    # meta.json is written last: a folder without it is an incomplete save
    atomic_write_json(ckpt_path / "meta.json", meta)

    print(f"Checkpoint saved to {ckpt_path}")

    prune_old_checkpoints(checkpoint_dir, max_checkpoints, keep_path=ckpt_path)

    return ckpt_path


def _load_checkpoint_weights_and_meta(
    checkpoint_path: str | Path,
    expected_config: Optional[dict[str, str]] = None,
) -> tuple[dict[str, torch.Tensor], dict, Path]:
    """Validate `meta.json`, `optimizer.pt` presence, and `model.safetensors` header/weights without loading `optimizer.pt`."""
    checkpoint_path = Path(checkpoint_path)
    meta_path = checkpoint_path / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"No complete checkpoint at {checkpoint_path} (missing meta.json)")

    opt_pt_path = checkpoint_path / "optimizer.pt"
    if not opt_pt_path.exists():
        if (checkpoint_path / "optimizer.safetensors").exists():
            raise ValueError(
                f"--resume_training: checkpoint {checkpoint_path} contains an MLX optimizer state "
                f"(optimizer.safetensors) without a PyTorch optimizer state (optimizer.pt). "
                f"Mid-run --resume_training must stay within the same framework; to continue "
                f"training from these weights in PyTorch, start a new run with "
                f"--finetune_from {checkpoint_path / 'model.safetensors'}."
            )
        raise FileNotFoundError(f"--resume_training: missing PyTorch optimizer state {opt_pt_path}")

    with open(meta_path) as f:
        meta = json.load(f)

    model_path = checkpoint_path / "model.safetensors"
    with safe_open(str(model_path), framework="pt", device="cpu") as f:
        ckpt_config = f.metadata()
        if expected_config is not None:
            validate_safetensors_metadata(
                ckpt_config, model_path, expected_arch=expected_config, mode="--resume_training"
            )
        weights = {k: f.get_tensor(k).to(dtype=torch.float32).contiguous() for k in f.keys()}

    return weights, meta, opt_pt_path


def load_checkpoint(
    checkpoint_path: str | Path,
    expected_config: Optional[dict[str, str]] = None,
) -> tuple[dict[str, torch.Tensor], dict, dict]:
    """Load a PyTorch training checkpoint (`model.safetensors` + `optimizer.pt` + `meta.json`)."""
    weights, meta, opt_pt_path = _load_checkpoint_weights_and_meta(checkpoint_path, expected_config=expected_config)
    opt_state = torch.load(opt_pt_path, map_location="cpu", weights_only=True)
    return weights, opt_state, meta


def _load_finetune_header(
    init_path: str | Path,
    vocab_size: int,
    rank: int,
    world_size: int,
    device: torch.device,
) -> tuple[Optional[dict[str, torch.Tensor]], dict[str, int]]:
    """Load `--finetune_from` weights/header on rank 0 and sync architecture ints across DDP ranks."""
    arch_keys = ("num_layers", "dim", "num_heads", "context_size")
    init_weights: Optional[dict[str, torch.Tensor]] = None
    load_err: Optional[Exception] = None
    arch_vals = [0, 0, 0, 0]

    if rank == 0:
        try:
            init_weights, init_config = load_init_weights(init_path)
            parsed = validate_safetensors_metadata(
                init_config, init_path, expected_vocab_size=vocab_size, mode="--finetune_from"
            )
            arch_vals = [parsed[k] for k in arch_keys]
        except Exception as e:
            load_err = e

    if world_size > 1:
        payload = [1, *arch_vals] if (rank == 0 and load_err is None) else [0, 0, 0, 0, 0]
        t = torch.tensor(payload, dtype=torch.int64, device=device)
        dist.broadcast(t, src=0)
        synced = [int(v) for v in t.tolist()]
        if synced[0] != 1:
            if load_err is not None:
                raise load_err
            raise RuntimeError(f"--finetune_from failed on rank 0 ({init_path}); aborting rank {rank}.")
        arch_vals = synced[1:]
    elif load_err is not None:
        raise load_err

    return init_weights, dict(zip(arch_keys, arch_vals))


def _preflight_resume(
    run_dir: Optional[Path],
    resume_run_err: Optional[Exception],
    checkpoint_dir_arg: Optional[str],
    model_config: dict[str, str],
    raw_model: Transformer,
    rank: int,
    world_size: int,
    device: torch.device,
):
    """Rank-0 preflight for `--resume_training` with DDP status broadcast so all ranks abort cleanly on error."""
    loaded = (None, None, None, None)
    preflight_err = resume_run_err

    if rank == 0 and preflight_err is None:
        try:
            ckpt_dir = Path(checkpoint_dir_arg) if checkpoint_dir_arg else run_dir / "checkpoints"
            ckpt_path = find_latest_checkpoint(ckpt_dir)
            weights, meta, opt_pt_path = _load_checkpoint_weights_and_meta(ckpt_path, expected_config=model_config)
            weights = _validate_and_cast_state_dict(weights, raw_model, str(ckpt_path / "model.safetensors"))
            opt_state = torch.load(opt_pt_path, map_location="cpu", weights_only=True)
            if not isinstance(opt_state, dict) or "param_groups" not in opt_state or "state" not in opt_state:
                raise ValueError(f"--resume_training: invalid optimizer state structure in {opt_pt_path}")
            expected_group_lens = [
                sum(1 for p in raw_model.parameters() if p.requires_grad and p.ndim < 2),
                sum(1 for p in raw_model.parameters() if p.requires_grad and p.ndim >= 2),
            ]
            loaded_group_lens = [len(g.get("params", ())) for g in opt_state["param_groups"]]
            if loaded_group_lens != expected_group_lens:
                raise ValueError(
                    f"--resume_training: optimizer param group mismatch in {opt_pt_path}: "
                    f"expected {expected_group_lens}, got {loaded_group_lens}"
                )
            loaded = (ckpt_path, weights, opt_state, meta)
        except Exception as e:
            preflight_err = e

    if world_size > 1:
        ok = torch.tensor([1 if (rank == 0 and preflight_err is None) else 0], dtype=torch.int64, device=device)
        dist.broadcast(ok, src=0)
        if int(ok.item()) != 1:
            if preflight_err is not None:
                raise preflight_err
            raise RuntimeError(f"--resume_training preflight failed on rank 0; aborting rank {rank}.")
    elif preflight_err is not None:
        raise preflight_err

    return loaded


def main(args, start_time: float) -> None:
    """Run PyTorch Transformer training (single-device or `torchrun` DDP)."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))

    def log(*msg, **kwargs):
        if rank == 0:
            print(*msg, **kwargs)

    # Resolve execution device and optional DDP process group
    if world_size > 1:
        if args.gpu and torch.cuda.is_available():
            dist_backend = "nccl"
            torch.cuda.set_device(local_rank)
            device_str = f"cuda:{local_rank}"
        else:
            dist_backend = "gloo"
            device_str = "cpu"
            if args.gpu and rank == 0:
                if _is_mps_available():
                    print(
                        "Note: PyTorch DDP does not support MPS (no NCCL backend for MPS); "
                        "running distributed training on CPU with gloo."
                    )
                else:
                    print(
                        "Note: --gpu requested under DDP, but CUDA is unavailable; "
                        "running distributed training on CPU with gloo."
                    )
        dist.init_process_group(backend=dist_backend)
    else:
        device_str = resolve_device(None) if args.gpu else "cpu"

    device = torch.device(device_str)
    device_type = device.type
    log(f"PyTorch Device: {device_str}")

    try:
        context_size = args.context_size
        steps_per_eval = args.steps_per_eval
        steps_per_report = args.steps_per_report
        patience = args.patience
        max_eval_batches = args.max_eval_batches
        max_test_batches = args.max_test_batches
        max_train_tokens = args.max_train_tokens
        seed = args.seed
        grad_accum = args.grad_accum

        # Gather per-rank batch sizes and validate matching dtype / grad_accum across DDP ranks
        if world_size > 1:
            local_bs = torch.zeros(world_size, dtype=torch.int64, device=device)
            local_bs[rank] = int(args.batch_size)
            dist.all_reduce(local_bs, op=dist.ReduceOp.SUM)
            global_batch_sizes = [int(x) for x in local_bs.tolist()]

            bf16_flag = torch.tensor([1 if args.dtype == "bfloat16" else 0], dtype=torch.int64, device=device)
            dist.all_reduce(bf16_flag, op=dist.ReduceOp.SUM)
            n_bf16 = int(bf16_flag.item())
            if n_bf16 not in (0, world_size):
                raise ValueError(f"--dtype differs between ranks ({n_bf16}/{world_size} use bfloat16)")

            local_accum = torch.zeros(world_size, dtype=torch.int64, device=device)
            local_accum[rank] = int(grad_accum)
            dist.all_reduce(local_accum, op=dist.ReduceOp.SUM)
            global_accums = [int(a) for a in local_accum.tolist()]
            if len(set(global_accums)) > 1:
                raise ValueError(f"--grad_accum differs between ranks: {global_accums}")
        else:
            global_batch_sizes = [int(args.batch_size)]

        my_batch_size = global_batch_sizes[rank]
        total_batch_size = sum(global_batch_sizes)
        eval_batch_size = min(global_batch_sizes)
        tokens_per_iter = total_batch_size * grad_accum * context_size

        if rank == 0 and world_size > 1:
            print("---------------------------------------")
            print("--- Distributed Training Initialized ---")
            print(f"Total Workers: {world_size}")
            print(f"Global Batch Sizes: {global_batch_sizes} (Total: {total_batch_size})")
            print("---------------------------------------")

        # Set model directory (defer run-dir creation until all preflight checks pass)
        model_dir = args.model_dir
        if model_dir is None:
            model_dir = Path(__file__).resolve().parent.parent / "model_dataset"
        path = Path(model_dir)

        # Load dataset splits and tokenizer
        token_path = path / "tokens.json"
        train_path = path / "train.bin"
        valid_path = path / "valid.bin"
        test_path = path / "test.bin"
        log(f"Loading Data From: {model_dir}")

        verbose = rank == 0
        train = Load(train_path, max_tokens=max_train_tokens, verbose=verbose)
        valid = Load(valid_path, verbose=verbose)
        test = Load(test_path, verbose=verbose)

        raw_tokenizer = Tokenizer.from_file(str(token_path))
        vocab_size = raw_tokenizer.get_vocab_size()
        start_id = raw_tokenizer.token_to_id("<START>")
        if start_id is None:
            raise ValueError(f"{token_path} has no <START> token; windows cannot be aligned to molecules (#28)")

        # Fine-tuning header load (rank 0) + architecture sync before model init
        init_weights = None
        if args.finetune_from:
            init_weights, init_arch = _load_finetune_header(
                args.finetune_from, vocab_size, rank, world_size, device
            )
            for key, from_model in init_arch.items():
                if getattr(args, key) != from_model:
                    log(f"{key}: config {getattr(args, key)} -> {from_model} (from --finetune_from)")
                setattr(args, key, from_model)
            context_size = args.context_size
            tokens_per_iter = total_batch_size * grad_accum * context_size
            log(f"Fine-tuning from {args.finetune_from}")

        # Seed RNGs deterministically
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)
        random.seed(seed)

        use_bf16 = _resolve_bf16_support(device_type, args.dtype, log_fn=log)

        # Initialize fp32 master model
        raw_model = Transformer(
            vocab_size=vocab_size,
            num_layers=args.num_layers,
            dims=args.dim,
            num_heads=args.num_heads,
            checkpoint=args.grad_checkpoint,
        )

        # Apply --finetune_from weights strictly before moving to device / DDP broadcast
        if args.finetune_from:
            val_err: Optional[Exception] = None
            if rank == 0:
                try:
                    validated = _validate_and_cast_state_dict(init_weights, raw_model, str(args.finetune_from))
                    raw_model.load_state_dict(validated, strict=True)
                    del validated
                except Exception as e:
                    val_err = e
            init_weights = None
            if world_size > 1:
                ok = torch.tensor([1 if (rank == 0 and val_err is None) else 0], dtype=torch.int64, device=device)
                dist.broadcast(ok, src=0)
                if int(ok.item()) != 1:
                    if val_err is not None:
                        raise val_err
                    raise RuntimeError(
                        f"--finetune_from weight validation failed on rank 0 ({args.finetune_from}); "
                        f"aborting rank {rank}."
                    )
            elif val_err is not None:
                raise val_err

        model_config = {
            k: str(v)
            for k, v in dict(
                vocab_size=vocab_size,
                num_layers=args.num_layers,
                dim=args.dim,
                num_heads=args.num_heads,
                context_size=context_size,
            ).items()
        }

        total_params = sum(p.numel() for p in raw_model.parameters())
        nparams = sum(p.numel() for k, p in raw_model.named_parameters() if "embedding" not in k)
        resolve_run_schedule(
            args,
            len(train),
            tokens_per_iter,
            total_params=total_params,
            non_embedding_params=nparams,
            log_fn=log,
        )

        # Resolve run folder without creating on disk yet; create only after preflight checks pass
        run_dir, resume_run_err = resolve_run_dir(
            path,
            args.resume_training,
            rank=rank,
            create=False,
            checkpoint_dir=args.checkpoint_dir,
            output_dir=args.output_dir,
        )

        # Preflight --resume_training BEFORE moving/wrapping DDP or creating run_dir / CSV
        resumed = None
        if args.resume_training:
            resumed = _preflight_resume(
                run_dir,
                resume_run_err,
                args.checkpoint_dir,
                model_config,
                raw_model,
                rank,
                world_size,
                device,
            )
            if rank == 0:
                ckpt_path, weights, opt_state_preflight, meta = resumed
                raw_model.load_state_dict(weights, strict=True)
                del weights
                resumed = (ckpt_path, opt_state_preflight, meta)
                del opt_state_preflight
                print(f"Resuming from {ckpt_path}")
                run_check = {
                    "seed": seed,
                    "global_batch_sizes": global_batch_sizes,
                    "context_size": context_size,
                    "num_iters": args.num_iters,
                    "grad_accum": grad_accum,
                }
                for warning in format_resume_warnings(meta, run_check):
                    print(warning)

        if rank == 0 and run_dir is not None:
            run_dir.mkdir(parents=True, exist_ok=True)
            copy_tokenizer_to_run_dir(token_path, run_dir)
            print(f"Save Location: {run_dir}")

        raw_model.to(device=device, dtype=torch.float32)

        # Wrap in DistributedDataParallel (automatically broadcasts rank 0 weights to all ranks)
        if world_size > 1:
            ddp_kwargs = {"device_ids": [local_rank], "output_device": local_rank} if device_type == "cuda" else {}
            model = DistributedDataParallel(raw_model, **ddp_kwargs)
        else:
            model = raw_model

        # AdamW with weight_decay=0.0 on 1-D params (LayerNorm scales/shifts, biases) and weight_decay on 2-D matrices
        no_decay_params = [p for p in raw_model.parameters() if p.requires_grad and p.ndim < 2]
        decay_params = [p for p in raw_model.parameters() if p.requires_grad and p.ndim >= 2]
        optimizer = torch.optim.AdamW(
            [
                {"params": no_decay_params, "weight_decay": 0.0},
                {"params": decay_params, "weight_decay": args.weight_decay},
            ],
            lr=args.learning_rate,
        )

        # Initialize training_log.csv (rank 0 only, after preflight succeeds)
        log_savepath = run_dir / "training_log.csv" if run_dir is not None else None
        if rank == 0 and not args.resume_training:
            init_training_log(log_savepath)

        # Counters & checkpoint settings
        total_global_tokens = 0
        losses: list[torch.Tensor] = []
        best_val_loss = float("inf")
        patience_counter = 0
        start_iter = 0
        early_stopped = False

        checkpoint_interval = args.checkpoint_interval
        checkpoint_dir = args.checkpoint_dir or (run_dir / "checkpoints" if run_dir is not None else None)
        max_checkpoints = args.max_checkpoints
        if rank == 0 and checkpoint_interval is not None:
            print(f"CHECKPOINTING ENABLED: every {checkpoint_interval} iterations to {checkpoint_dir}")

        train_iterator = iterate_batches_np(
            global_batch_sizes, context_size, train, start_id, rank=rank, world_size=world_size, seed=seed
        )

        # Restore optimizer state & counters on resume: prefer local CPU disk read per rank
        # (avoids multi-GB GPU broadcast on single-node/shared-FS), falling back to broadcast on
        # multi-node DDP when non-zero ranks do not share the checkpoint filesystem.
        if args.resume_training:
            if rank == 0:
                ckpt_path_obj, preflight_opt_state, meta = resumed
                ckpt_path_str = str(ckpt_path_obj)
            else:
                ckpt_path_str, preflight_opt_state, meta = None, None, None
            resumed = None

            if world_size > 1:
                payload = [ckpt_path_str, meta]
                dist.broadcast_object_list(payload, src=0)
                ckpt_path_str, meta = payload
                opt_file = Path(ckpt_path_str) / "optimizer.pt"
                all_have_local = torch.tensor([1 if opt_file.is_file() else 0], dtype=torch.int64, device=device)
                dist.all_reduce(all_have_local, op=dist.ReduceOp.MIN)
                if int(all_have_local.item()) == 1:
                    opt_state = (
                        preflight_opt_state
                        if rank == 0
                        else torch.load(opt_file, map_location="cpu", weights_only=True)
                    )
                else:
                    opt_box = [preflight_opt_state if rank == 0 else None]
                    dist.broadcast_object_list(opt_box, src=0)
                    opt_state = opt_box[0]
                dist.barrier()
            else:
                opt_state = preflight_opt_state

            optimizer.load_state_dict(opt_state)
            del opt_state, preflight_opt_state
            # Honor any CLI/YAML --weight_decay override on resume (matching MLX trainer behavior)
            optimizer.param_groups[0]["weight_decay"] = 0.0
            optimizer.param_groups[1]["weight_decay"] = args.weight_decay

            start_iter = int(meta["iteration"])
            total_global_tokens = int(meta.get("total_global_tokens", start_iter * tokens_per_iter))
            best_val_loss = float(meta["best_val_loss"])
            patience_counter = int(meta["patience_counter"])

            if rank == 0:
                if os.path.exists(log_savepath):
                    prune_training_log(log_savepath, start_iter)
                else:
                    init_training_log(log_savepath)

            for _ in range(start_iter * grad_accum):
                next(train_iterator)

            log(f"Resumed at iteration {start_iter} ({total_global_tokens:,} tokens)")

        # Record settings for this run
        if rank == 0:
            write_args_json(run_dir, args, start_iter=start_iter)

        # Scale local DDP gradients by (my_batch_size * world_size / total_batch_size) so DDP's
        # equal-weight average across ranks produces the exact sample-weighted global gradient.
        ddp_grad_scale = (my_batch_size * world_size / total_batch_size) if world_size > 1 else 1.0

        model.train()
        tic = time.perf_counter()

        for current_iter in range(start_iter, args.num_iters):
            lr = compute_lr(current_iter, args.learning_rate, args.num_iters, args.lr_warmup)
            for group in optimizer.param_groups:
                group["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            step_loss_t: Optional[torch.Tensor] = None

            for micro_step in range(grad_accum):
                batch_np = next(train_iterator)
                batch = torch.from_numpy(batch_np.astype(np.int64, copy=False)).to(device=device, dtype=torch.long)
                is_last_micro = micro_step == grad_accum - 1
                sync_ctx = (
                    model.no_sync()
                    if (world_size > 1 and not is_last_micro)
                    else contextlib.nullcontext()
                )
                with sync_ctx:
                    loss = loss_fn(model, batch, reduction="mean", use_bf16=use_bf16, device_type=device_type)
                    ((loss / grad_accum) * ddp_grad_scale).backward()
                detached_loss = loss.detach().float()
                step_loss_t = detached_loss if step_loss_t is None else (step_loss_t + detached_loss)

            step_loss_t = step_loss_t / grad_accum
            if world_size > 1:
                loss_t = step_loss_t.to(dtype=torch.float64) * my_batch_size
                dist.all_reduce(loss_t, op=dist.ReduceOp.SUM)
                step_loss_t = (loss_t / total_batch_size).float()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            losses.append(step_loss_t)
            total_global_tokens += tokens_per_iter

            # Reporting (syncs on-device loss scalars once per report window after optimizer.step)
            if (current_iter + 1) % steps_per_report == 0:
                train_loss = float(torch.stack(losses).mean().item())
                toc = time.perf_counter()
                tokens_processed = tokens_per_iter * len(losses)
                tokens_per_sec = tokens_processed / max(toc - tic, 1e-9)

                if rank == 0:
                    device_name = {"cuda": "GPU", "mps": "MPS", "cpu": "CPU"}.get(device_type, device_type.upper())
                    worker_strings = [
                        f"{device_name}{i} Tokens: {global_batch_sizes[i] * grad_accum * context_size * (current_iter + 1):,}"
                        for i in range(world_size)
                    ]
                    print(
                        f"Iter {current_iter + 1}: | "
                        f"Loss {train_loss:.3f} | "
                        f"Throughput: {tokens_per_sec:,.0f} tok/sec | "
                        f"Total Tokens: {total_global_tokens:,} | "
                        f"{' | '.join(worker_strings)}"
                    )
                    append_training_log(log_savepath, current_iter + 1, "train", train_loss)

                losses = []
                tic = time.perf_counter()

            # Validation (all ranks evaluate & all-reduce so early stopping agrees)
            if (current_iter + 1) % steps_per_eval == 0:
                val_loss = eval_fn(
                    raw_model,
                    valid,
                    context_size,
                    eval_batch_size,
                    start_id,
                    max_eval_batches,
                    rank,
                    world_size,
                    device=device,
                    use_bf16=use_bf16,
                )
                improved = val_loss < best_val_loss
                stop, best_val_loss, patience_counter = early_stopping(
                    val_loss, best_val_loss, patience, patience_counter
                )
                if rank == 0:
                    print(f"Iter {current_iter + 1}: | Val loss {val_loss:.3f} | Val ppl {safe_ppl(val_loss):.3f}")
                    append_training_log(log_savepath, current_iter + 1, "val", val_loss)
                    if improved:
                        best_savepath = run_dir / "model-best-validation.safetensors"
                        save_portable_weights(raw_model, best_savepath, model_config)
                        print(f"New best val loss. Model saved to {best_savepath}")
                if stop:
                    early_stopped = True
                    log(f"Early stopping: no improvement in {patience} validations.")
                    break
                losses = []
                tic = time.perf_counter()

            # Checkpointing (after validation so meta records updated best_val_loss)
            if checkpoint_interval is not None and (
                (current_iter + 1) % checkpoint_interval == 0 or current_iter + 1 == args.num_iters
            ):
                if rank == 0:
                    meta = build_checkpoint_meta(
                        iteration=current_iter + 1,
                        total_global_tokens=total_global_tokens,
                        best_val_loss=best_val_loss,
                        patience_counter=patience_counter,
                        seed=seed,
                        global_batch_sizes=global_batch_sizes,
                        context_size=context_size,
                        num_iters=args.num_iters,
                        grad_accum=grad_accum,
                        run_dir=run_dir,
                    )
                    save_checkpoint(raw_model, optimizer, meta, checkpoint_dir, model_config, max_checkpoints)
                    print(f"Checkpoint saved after {total_time(start_time)}")
                losses = []
                tic = time.perf_counter()

        # Final portable model weights (rank 0 only; saved before any best-weight restore for test eval)
        if rank == 0:
            model_savepath = run_dir / "model.safetensors"
            save_portable_weights(raw_model, model_savepath, model_config)
            print(f"\nModel Saved to {model_savepath}")

        if args.eval_test:
            # When early stopping terminated training, evaluate the best validation checkpoint rather
            # than the degraded post-patience weights.
            if early_stopped:
                best_savepath = run_dir / "model-best-validation.safetensors" if run_dir is not None else None
                has_best = bool(rank == 0 and best_savepath is not None and best_savepath.is_file())
                if world_size > 1:
                    has_best_t = torch.tensor([1 if has_best else 0], dtype=torch.int64, device=device)
                    dist.broadcast(has_best_t, src=0)
                    has_best = bool(int(has_best_t.item()) == 1)
                if has_best:
                    if rank == 0:
                        best_weights, _ = load_init_weights(best_savepath)
                        validated_best = _validate_and_cast_state_dict(best_weights, raw_model, str(best_savepath))
                        raw_model.load_state_dict(validated_best, strict=True)
                        raw_model.to(device=device, dtype=torch.float32)
                        print(f"Restoring best validation weights from {best_savepath} for test evaluation.")
                    if world_size > 1:
                        for p in raw_model.parameters():
                            dist.broadcast(p.data, src=0)
            test_loss = eval_fn(
                raw_model,
                test,
                context_size,
                eval_batch_size,
                start_id,
                max_test_batches,
                rank,
                world_size,
                desc="Testing",
                device=device,
                use_bf16=use_bf16,
            )
            log(f"Test loss {test_loss:.3f}, Test ppl {safe_ppl(test_loss):.3f}.")

        if world_size > 1:
            dist.barrier()

        print_completion_banner(start_time, rank=rank, world_size=world_size, resumed=args.resume_training)
    finally:
        if world_size > 1 and dist.is_initialized():
            dist.destroy_process_group()


def run_cli(argv=None) -> None:
    """Parse CLI arguments and run PyTorch training."""
    start_time = time.time()
    args = parse_train_args(argv, description="Train a decoder-only Transformer LM with PyTorch.")
    main(args, start_time)


if __name__ == "__main__":
    run_cli()
