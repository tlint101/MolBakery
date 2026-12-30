"""
Modified from Apple transformer_lm example code
https://github.com/ml-explore/mlx-examples/tree/main/transformer_lm
"""

import os
import time
import json
import random
import itertools
from tqdm import tqdm
from pathlib import Path
from tokenizers import Tokenizer
from functools import partial
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map, tree_unflatten
from molbakery.dataset import Load
from molbakery.train_common import (
    append_training_log,
    atomic_write_json,
    build_checkpoint_meta,
    copy_tokenizer_to_run_dir,
    early_stopping,
    find_latest_checkpoint,
    format_resume_warnings,
    init_training_log,
    iterate_batches_np,
    load_config,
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
from typing import Optional
import numpy as np


class KVCache:
    """Preallocated per-layer KV cache for autoregressive decoding (external to Transformer weights)."""

    def __init__(self, step: int = 256):
        if isinstance(step, bool) or not isinstance(step, int) or step < 1:
            raise ValueError(f"KVCache step must be an integer >= 1, got {step!r}")
        self.keys = None
        self.values = None
        self.offset = 0
        self.step = step

    def update_and_fetch(self, keys: mx.array, values: mx.array):
        prev = self.offset
        seq_len = keys.shape[2]
        if self.keys is None or (prev + seq_len) > self.keys.shape[2]:
            B, H, _, D = keys.shape
            n_steps = (self.step + seq_len - 1) // self.step
            new_k = mx.zeros((B, H, n_steps * self.step, D), dtype=keys.dtype)
            new_v = mx.zeros((B, H, n_steps * self.step, D), dtype=values.dtype)
            if self.keys is not None:
                if prev < self.keys.shape[2]:
                    self.keys = self.keys[..., :prev, :]
                    self.values = self.values[..., :prev, :]
                self.keys = mx.concatenate([self.keys, new_k], axis=2)
                self.values = mx.concatenate([self.values, new_v], axis=2)
            else:
                self.keys, self.values = new_k, new_v
        self.offset += seq_len
        self.keys[..., prev:self.offset, :] = keys
        self.values[..., prev:self.offset, :] = values
        return self.keys[..., :self.offset, :], self.values[..., :self.offset, :]

    def broadcast_batch(self, batch_size: int):
        """Expand a B=1 prefilled prompt cache to batch_size independent lanes."""
        if self.keys is None or self.keys.shape[0] == batch_size:
            return
        if self.keys.shape[0] != 1:
            raise ValueError(f"broadcast_batch requires B=1 cache, got B={self.keys.shape[0]}")
        _, H, cap, D = self.keys.shape
        valid_k = mx.broadcast_to(self.keys[..., :self.offset, :], (batch_size, H, self.offset, D))
        valid_v = mx.broadcast_to(self.values[..., :self.offset, :], (batch_size, H, self.offset, D))
        new_k = mx.zeros((batch_size, H, cap, D), dtype=self.keys.dtype)
        new_v = mx.zeros((batch_size, H, cap, D), dtype=self.values.dtype)
        new_k[..., :self.offset, :] = valid_k
        new_v[..., :self.offset, :] = valid_v
        self.keys = new_k
        self.values = new_v

    def filter(self, keep_indices: mx.array):
        """Compact cache along the batch dimension to active lanes only."""
        if self.keys is not None:
            self.keys = self.keys[keep_indices]
            self.values = self.values[keep_indices]


class Attention(nn.Module):
    """multi-head self-attention with RoPE applied to queries and keys"""

    def __init__(self, dims: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.query_proj = nn.Linear(dims, dims, bias=False)
        self.key_proj = nn.Linear(dims, dims, bias=False)
        self.value_proj = nn.Linear(dims, dims, bias=False)
        self.out_proj = nn.Linear(dims, dims, bias=False)
        # rotate each head's q/k by position, so q·k depends on the distance between tokens
        self.rope = nn.RoPE(dims // num_heads, traditional=False, base=10000)

    def __call__(self, x, cache=None):
        B, L, D = x.shape
        # (B, L, D) -> (B, heads, L, head_dim)
        q, k, v = (proj(x).reshape(B, L, self.num_heads, -1).transpose(0, 2, 1, 3)
                   for proj in (self.query_proj, self.key_proj, self.value_proj))
        if cache is not None:
            q = self.rope(q, offset=cache.offset)
            k = self.rope(k, offset=cache.offset)
            k, v = cache.update_and_fetch(k, v)
            mask = "causal" if L > 1 else None
        else:
            q, k = self.rope(q), self.rope(k)
            mask = "causal"
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=q.shape[-1] ** -0.5, mask=mask)
        return self.out_proj(out.transpose(0, 2, 1, 3).reshape(B, L, D))


class TransformerBlock(nn.Module):
    """Pre-norm decoder block: same LayerNorm + ReLU MLP as nn.TransformerEncoderLayer."""

    def __init__(self, dims: int, num_heads: int):
        super().__init__()
        self.attention = Attention(dims, num_heads)
        self.ln1 = nn.LayerNorm(dims)
        self.ln2 = nn.LayerNorm(dims)
        self.linear1 = nn.Linear(dims, 4 * dims)
        self.linear2 = nn.Linear(4 * dims, dims)

    def __call__(self, x, cache=None):
        x = x + self.attention(self.ln1(x), cache=cache)
        return x + self.linear2(nn.relu(self.linear1(self.ln2(x))))


class Transformer(nn.Module):
    def __init__(self, vocab_size: int, num_layers: int, dims: int, num_heads: int, checkpoint: bool):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, dims)
        self.layers = [TransformerBlock(dims, num_heads) for _ in range(num_layers)]
        self.checkpoint = checkpoint  # recompute activations in backward to save memory
        self.ln = nn.LayerNorm(dims)

    def make_cache(self, step: int = 256) -> list[KVCache]:
        """Create one external KVCache per layer without adding attributes to the module."""
        return [KVCache(step=step) for _ in self.layers]

    def __call__(self, x, cache=None, last_only: bool = False):
        # embed tokens (positions are added inside attention by RoPE)
        x = self.embedding(x)
        if cache is None:
            for layer in self.layers:
                x = nn.utils.checkpoint(layer)(x) if (self.checkpoint and self.training) else layer(x)
        else:
            if len(cache) != len(self.layers):
                raise ValueError(f"Expected {len(self.layers)} KV caches, got {len(cache)}")
            for layer, layer_cache in zip(self.layers, cache):
                x = layer(x, cache=layer_cache)
        if last_only:
            x = x[:, -1:, :]
        # normalize output
        x = self.ln(x)
        # output layer tied to the input embedding (one vocab x dims matrix for both)
        return self.embedding.as_linear(x)


def iterate_batches(batch_size, context_size, dataset, start_id, rank=0, world_size=1, seed=0):
    """
    Iterate over a numpy memory map, yielding MLX int32 arrays of shape (local_batch_size, context_size + 1).
    Thin MLX wrapper over :func:`molbakery.train_common.iterate_batches_np`.
    """
    for batch_np in iterate_batches_np(batch_size, context_size, dataset, start_id, rank, world_size, seed):
        yield mx.array(batch_np)


def eval_fn(model, dataset, context_size, eval_batch_size, start_id, max_batches: Optional[int] = 200,
            rank: int = 0, world_size: int = 1, desc: str = "Validation"):
    """
    Compute average loss per token on the validation/test set. Always uses the first max_batches batches in order,
    so every eval sees the same data. Batches are split across ranks and the totals are summed, so every rank
    returns the identical loss. Function should be:
    Total Tokens = max_batches * eval_batch_size * context_size
    :param model:
        MLX Transformer model.
    :param dataset:
        Dataset for evaluation.
    :param context_size:
        Context size in tokens of the model.
    :param eval_batch_size:
        Minibatch size, a single int (training uses a per-rank list instead). Must match on every rank.
        Tokens Per Batch = Eval Batch Size X Context Size
    :param start_id:
        Token id of <START>. Windows are snapped to these so evaluation matches training (#28/#37).
    :param max_batches:
        Number of batches to evaluate. None = the whole dataset.
    :param rank:
        This worker's rank.
    :param world_size:
        Number of workers.
    :param desc:
        Progress bar label.
    """
    window_size = context_size + 1
    head, window_starts, eff_batch_size, batches_to_run = prepare_eval_plan(
        dataset, context_size, eval_batch_size, start_id, max_batches, rank=rank, desc=desc
    )

    was_training = model.training
    model.eval()
    rank_loss = 0.0
    rank_tokens = 0
    try:
        # rank i takes batches i, i + world_size, ...
        for batch in tqdm(range(rank, batches_to_run, world_size), desc=desc, disable=rank != 0):
            batch_starts = window_starts[batch * eff_batch_size: (batch + 1) * eff_batch_size]
            inputs = mx.array(np.stack([head[i: i + window_size] for i in batch_starts]).astype(np.int32))
            rank_loss += float(loss_fn(model, inputs, reduction="sum").item())
            rank_tokens += int(inputs.shape[0]) * context_size
    finally:
        if was_training:
            model.train()

    if world_size > 1:
        # Mac: CPU stream so the faster Mac doesn't hit the GPU timeout while waiting (see cpu_sync)
        stream = None if mx.cuda.is_available() else mx.cpu
        total_tokens = int(mx.distributed.all_sum(mx.array([rank_tokens], dtype=mx.int64), stream=stream).item())
        if total_tokens == 0:
            raise ValueError(f"{desc} evaluated 0 tokens (max_batches={max_batches}).")
        # Each rank contributes its O(1) share of the global mean -> no float32 truncation past 2^24 tokens
        weighted_avg = rank_loss / total_tokens
        return float(mx.distributed.all_sum(mx.array([weighted_avg], dtype=mx.float32), stream=stream).item())

    # average loss per token
    if rank_tokens == 0:
        raise ValueError(f"{desc} evaluated 0 tokens (max_batches={max_batches}).")

    return rank_loss / rank_tokens


def loss_fn(model, inputs, reduction="mean"):
    """calculate cross-entropy loss"""
    x, y = inputs[..., :-1], inputs[..., 1:]
    # fp32 logits
    logits = model(x).astype(mx.float32)
    return nn.losses.cross_entropy(logits, y, reduction=reduction)


def load_init_weights(init_path):
    """
    Used for fine-tuning a model. Load pretrained weights from base model (--finetune_from). Only the weights will be
    pulled -  the optimizer, LR schedule, counters - and files in the run folder will not be touched.
    These are differences when using the --resume flag.
    :param init_path: str
        Path to a model.safetensors for fine-tuning.
    :return: (weights, config) - weights as a nested tree, config as the header dict of strings.
    """
    init_path = Path(init_path)
    if not init_path.exists():
        raise FileNotFoundError(f"--finetune_from: no such file {init_path}")

    weights, config = mx.load(str(init_path), return_metadata=True)
    validate_safetensors_metadata(config, init_path, mode="--finetune_from")

    # file is written flat (tree_flatten); model.update() needs the nested tree
    return tree_unflatten(list(weights.items())), config


def validate_and_cast_init_weights(init_weights, master, source_label="--finetune_from"):
    """
    Strictly validate loaded weight keys and shapes against master before mutating it,
    and cast all leaves to fp32 so master weights remain float32.
    """
    loaded_flat = dict(tree_flatten(init_weights))
    expected_flat = dict(tree_flatten(master))

    missing = sorted(expected_flat.keys() - loaded_flat.keys())
    extra = sorted(loaded_flat.keys() - expected_flat.keys())
    if missing or extra:
        details = []
        if missing:
            details.append(f"missing keys ({len(missing)}): {missing}")
        if extra:
            details.append(f"unexpected keys ({len(extra)}): {extra}")
        raise ValueError(f"{source_label}: weight key mismatch ({'; '.join(details)})")

    for k, expected in expected_flat.items():
        actual = loaded_flat[k]
        if not hasattr(actual, "shape") or actual.shape != expected.shape:
            actual_shape = getattr(actual, "shape", type(actual).__name__)
            raise ValueError(
                f"{source_label}: shape mismatch for {k!r}: expected {expected.shape}, got {actual_shape}"
            )

    return tree_map(lambda p: p.astype(mx.float32), init_weights)


def _load_finetune_header(init_path, vocab_size: int, rank: int = 0, world_size: int = 1):
    """Load --finetune_from weights/header on rank 0 and broadcast architecture ints before model init."""
    arch_keys = ("num_layers", "dim", "num_heads", "context_size")
    init_weights = None
    load_err = None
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
        # Mac: CPU stream avoids Metal GPU timeouts while secondary ranks wait on rank-0 disk I/O
        sync_stream = None if mx.cuda.is_available() else mx.cpu
        payload = [1, *arch_vals] if (rank == 0 and load_err is None) else [0, 0, 0, 0, 0]
        synced = mx.distributed.all_sum(mx.array(payload, dtype=mx.int64), stream=sync_stream).tolist()
        if int(synced[0]) != 1:
            if load_err is not None:
                raise load_err
            raise RuntimeError(f"--finetune_from failed on rank 0 ({init_path}); aborting rank {rank}.")
        arch_vals = [int(v) for v in synced[1:]]
    elif load_err is not None:
        raise load_err

    return init_weights, dict(zip(arch_keys, arch_vals))


def _apply_finetune_weights(init_weights, master, model, dtype, source_label, rank: int = 0, world_size: int = 1):
    """Validate/cast fp32 --finetune_from weights on rank 0, broadcast across ranks, and update master/model in place."""
    val_err = None
    if rank == 0:
        try:
            init_weights = validate_and_cast_init_weights(init_weights, master, source_label)
        except Exception as e:
            val_err = e

    if world_size > 1:
        sync_stream = None if mx.cuda.is_available() else mx.cpu
        ok = int(mx.distributed.all_sum(
            mx.array([1 if (rank == 0 and val_err is None) else 0], dtype=mx.int64),
            stream=sync_stream,
        ).item())
        if ok != 1:
            if val_err is not None:
                raise val_err
            raise RuntimeError(f"--finetune_from weight validation failed on rank 0 ({source_label}); "
                               f"aborting rank {rank}.")
        # sorted keys: every rank all_sums fp32 tensors in the exact same order
        src_weights = init_weights if rank == 0 else master
        flat = sorted(tree_flatten(src_weights), key=lambda kv: kv[0])
        flat = [(k, mx.distributed.all_sum(v if rank == 0 else mx.zeros_like(v), stream=sync_stream))
                for k, v in flat]
        init_weights = tree_unflatten(flat)
    elif val_err is not None:
        raise val_err

    # pull updates into master (fp32) and model (dtype) in place
    master.update(init_weights)
    model.update(tree_map(lambda p: p.astype(dtype), master))


def build_lr_schedule(learning_rate: float, num_iters: int, lr_warmup: int):
    """Linear warmup to learning_rate, then cosine decay to 10% by num_iters."""
    if lr_warmup < 0:
        raise ValueError(f"lr_warmup must be at least 0, got {lr_warmup}")
    if lr_warmup == 0:
        return optim.cosine_decay(learning_rate, max(1, num_iters), end=learning_rate * 0.1)
    return optim.join_schedules(
        [optim.linear_schedule(0, learning_rate, lr_warmup),
         optim.cosine_decay(learning_rate, max(1, num_iters - lr_warmup), end=learning_rate * 0.1)],
        [lr_warmup],
    )


def _save_safetensors_atomic(save_path, arrays: dict, metadata: Optional[dict] = None) -> Path:
    """Atomically write MLX arrays to `.safetensors` via a `.partial.safetensors` sibling + os.replace."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    # Keep `.safetensors` suffix so mx.save_safetensors does not silently append a second extension
    partial_path = save_path.with_name(f".{save_path.stem}.partial.safetensors")
    try:
        if metadata is not None:
            mx.save_safetensors(str(partial_path), arrays, metadata=metadata)
        else:
            mx.save_safetensors(str(partial_path), arrays)
        os.replace(partial_path, save_path)
    except BaseException:
        partial_path.unlink(missing_ok=True)
        raise
    return save_path


def save_checkpoint(weights, optimizer, meta: dict, checkpoint_dir, model_config: dict,
                    max_checkpoints: Optional[int] = None):
    """
    Save weights, optimizer state and meta to <checkpoint_dir>/ckpt_<iteration>/.
    meta.json is written last: a folder without it is an incomplete save.
    If max_checkpoints is set, removes the oldest checkpoints beyond that limit.
    """
    if max_checkpoints is not None and max_checkpoints < 1:
        raise ValueError(f"max_checkpoints must be at least 1, got {max_checkpoints}")

    checkpoint_dir = Path(checkpoint_dir)
    ckpt_path = checkpoint_dir / f"ckpt_{meta['iteration']}"
    ckpt_path.mkdir(parents=True, exist_ok=True)

    _save_safetensors_atomic(ckpt_path / "model.safetensors", dict(tree_flatten(weights)), metadata=model_config)
    _save_safetensors_atomic(ckpt_path / "optimizer.safetensors", dict(tree_flatten(optimizer.state)))
    atomic_write_json(ckpt_path / "meta.json", meta)
    print(f"Checkpoint saved to {ckpt_path}")

    prune_old_checkpoints(checkpoint_dir, max_checkpoints, keep_path=ckpt_path)


def load_checkpoint(checkpoint_path, expected_config: Optional[dict] = None):
    """
    Load a checkpoint written by save_checkpoint.
    If expected_config is provided, validates the checkpoint's .safetensors metadata header
    against expected_config before returning.
    :return: (model weights tree, optimizer state tree, meta dict)
    """
    checkpoint_path = Path(checkpoint_path)
    meta_path = checkpoint_path / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"No complete checkpoint at {checkpoint_path} (missing meta.json)")

    opt_path = checkpoint_path / "optimizer.safetensors"
    if not opt_path.exists():
        if (checkpoint_path / "optimizer.pt").exists():
            raise ValueError(
                f"--resume_training: checkpoint {checkpoint_path} contains a PyTorch optimizer state "
                f"(optimizer.pt) without an MLX optimizer state (optimizer.safetensors). "
                f"Mid-run --resume_training must stay within the same framework; to continue "
                f"training from these weights in MLX, start a new run with "
                f"--finetune_from {checkpoint_path / 'model.safetensors'}."
            )
        raise FileNotFoundError(f"--resume_training: missing MLX optimizer state {opt_path}")

    with open(meta_path) as f:
        meta = json.load(f)
    model_path = checkpoint_path / "model.safetensors"
    raw_weights, ckpt_config = mx.load(str(model_path), return_metadata=True)
    if expected_config is not None:
        validate_safetensors_metadata(
            ckpt_config, model_path, expected_arch=expected_config, mode="--resume_training"
        )
    weights = tree_unflatten(list(raw_weights.items()))
    optimizer_state = tree_unflatten(list(mx.load(str(opt_path)).items()))
    return weights, optimizer_state, meta


def _preflight_resume(run_dir, resume_run_err, checkpoint_dir_arg, model_config, master, optimizer,
                      rank: int = 0, world_size: int = 1):
    """
    Rank-0 preflight for --resume_training BEFORE compile warmup:
    verifies run_dir, locates latest numeric ckpt_*/meta.json, loads and validates
    checkpoint metadata & weights (casting to fp32), and notifies all ranks via an
    mx.int32 ok flag so secondary ranks abort cleanly instead of hanging at cpu_sync().
    Returns (ckpt_path, weights, opt_state, meta) on rank 0, or (None, None, None, None) on other ranks.
    """
    loaded = (None, None, None, None)
    preflight_err = resume_run_err

    if rank == 0 and preflight_err is None:
        try:
            ckpt_dir = Path(checkpoint_dir_arg) if checkpoint_dir_arg else run_dir / "checkpoints"
            ckpt_path = find_latest_checkpoint(ckpt_dir)
            weights, opt_state, meta = load_checkpoint(ckpt_path, expected_config=model_config)
            weights = validate_and_cast_init_weights(weights, master, str(ckpt_path / "model.safetensors"))
            expected_opt_flat = dict(tree_flatten(optimizer.state))
            loaded_opt_flat = dict(tree_flatten(opt_state))
            if loaded_opt_flat.keys() != expected_opt_flat.keys():
                missing = sorted(expected_opt_flat.keys() - loaded_opt_flat.keys())
                extra = sorted(loaded_opt_flat.keys() - expected_opt_flat.keys())
                raise ValueError(
                    f"--resume_training: optimizer state key mismatch in {ckpt_path} "
                    f"(missing={missing[:5]}, unexpected={extra[:5]})"
                )
            for k, exp in expected_opt_flat.items():
                if loaded_opt_flat[k].shape != exp.shape:
                    raise ValueError(
                        f"--resume_training: optimizer state shape mismatch for {k!r} in {ckpt_path}: "
                        f"expected {exp.shape}, got {loaded_opt_flat[k].shape}"
                    )
            loaded = (ckpt_path, weights, opt_state, meta)
        except Exception as e:
            preflight_err = e

    if world_size > 1:
        sync_stream = None if mx.cuda.is_available() else mx.cpu
        ok = int(mx.distributed.all_sum(
            mx.array([1 if (rank == 0 and preflight_err is None) else 0], dtype=mx.int32),
            stream=sync_stream,
        ).item())
        if ok != 1:
            if preflight_err is not None:
                raise preflight_err
            raise RuntimeError(f"--resume_training preflight failed on rank 0; aborting rank {rank}.")
    elif preflight_err is not None:
        raise preflight_err

    return loaded


def _apply_resume_checkpoint(resumed, master, model, optimizer, dtype, tokens_per_iter: int,
                             rank: int = 0, world_size: int = 1, cpu_sync_fn=None):
    """
    Broadcast preflight-loaded checkpoint weights, optimizer state, exact int64 counters
    (iteration, total_global_tokens, patience_counter), and float32 best_val_loss across ranks,
    then restore master, model, and optimizer.state strictly in place.
    Returns (start_iter, total_global_tokens, best_val_loss, patience_counter).
    """
    if rank == 0:
        _, weights, opt_state, meta = resumed
        saved_total_tokens = int(meta.get("total_global_tokens", meta["iteration"] * tokens_per_iter))
        int_counters = mx.array(
            [int(meta["iteration"]), saved_total_tokens, int(meta["patience_counter"])],
            dtype=mx.int64,
        )
        loss_counter = mx.array([float(meta["best_val_loss"])], dtype=mx.float32)
    else:
        # same-shaped zeros; all_sum hands every rank rank 0's values
        weights, opt_state = master, optimizer.state
        int_counters = mx.zeros(3, dtype=mx.int64)
        loss_counter = mx.zeros(1, dtype=mx.float32)

    ckpt = {"model": weights, "optimizer": opt_state}
    if world_size > 1:
        if cpu_sync_fn is not None:
            cpu_sync_fn()
        sync_stream = None if mx.cuda.is_available() else mx.cpu
        # sorted keys: every rank must all_sum the arrays in the same order
        flat = sorted(tree_flatten(ckpt), key=lambda kv: kv[0])
        flat = [(k, mx.distributed.all_sum(v if rank == 0 else mx.zeros_like(v), stream=sync_stream))
                for k, v in flat]
        ckpt = tree_unflatten(flat)
        int_counters = mx.distributed.all_sum(int_counters, stream=sync_stream)
        loss_counter = mx.distributed.all_sum(loss_counter, stream=sync_stream)

    master.update(ckpt["model"])
    model.update(tree_map(lambda p: p.astype(dtype), master))
    # load in place: the compiled apply_update holds references to these state dicts
    for opt, state in zip(optimizer.optimizers, ckpt["optimizer"]["states"]):
        opt.state.clear()
        opt.state.update(state)
    mx.eval(model.parameters(), optimizer.state, master, int_counters, loss_counter)

    start_iter, total_global_tokens, patience_counter = (int(x) for x in int_counters.tolist())
    best_val_loss = float(loss_counter.item())
    return start_iter, total_global_tokens, best_val_loss, patience_counter


def main(args, start_time):
    context_size = args.context_size
    steps_per_eval = args.steps_per_eval
    patience = args.patience
    max_eval_batches = args.max_eval_batches
    max_test_batches = args.max_test_batches
    max_train_tokens = args.max_train_tokens
    seed = args.seed

    # distribution
    dist = mx.distributed.init()
    world_size = dist.size()
    rank = dist.rank()

    # check if MLX world size do not agree with mpirun
    launched = int(os.environ.get("OMPI_COMM_WORLD_SIZE", world_size))
    if world_size != launched:
        raise RuntimeError(
            f"mpirun launched {launched} ranks but MLX sees a world of {world_size}. "
            f"MLX could not load libmpi.dylib - check -x DYLD_LIBRARY_PATH is in the mpirun command."
        )
    torchrun_world = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size == 1 and torchrun_world > 1:
        raise RuntimeError(
            f"torchrun launched WORLD_SIZE={torchrun_world} ranks, which MLX (`train_model`) does not "
            f"coordinate. Use `molbakery.train_torch` (or `molbakery-train --backend torch`) with `torchrun`, "
            f"or launch multi-rank MLX training with `mpirun`."
        )

    # dynamically build batch size list for distributed workstations
    if world_size > 1:
        # 1. Create an array of floats (0.0)
        local_array = [0.0] * world_size

        # 2. Put THIS Mac's batch size in as a float
        local_array[rank] = float(args.batch_size)

        # 3. Explicitly tell MLX to use float32 for the network sync
        mx_array = mx.array(local_array, dtype=mx.float32)
        shared_array = mx.distributed.all_sum(mx_array)

        # 4. Convert safely back to Python integers
        global_batch_sizes = [int(x) for x in shared_array.tolist()]
    else:
        global_batch_sizes = [args.batch_size]

    if world_size > 1:
        # for distributed training, confirm same dtype
        n_bf16 = mx.distributed.all_sum(mx.array([float(args.dtype == "bfloat16")])).item()
        if n_bf16 not in (0, world_size):
            raise ValueError(f"--dtype differs between Macs ({int(n_bf16)}/{world_size} use bfloat16)")
        # same grad_accum, or one Mac waits forever for the others' gradients (#24)
        local_array = [0.0] * world_size
        local_array[rank] = float(args.grad_accum)
        global_accums = mx.distributed.all_sum(mx.array(local_array)).tolist()
        if len(set(global_accums)) > 1:
            raise ValueError(f"--grad_accum differs between Macs: {[int(a) for a in global_accums]}")

    def log(*args, **kwargs):
        """print on rank 0 only, so multi-Mac runs don't duplicate every line"""
        if rank == 0:
            print(*args, **kwargs)

    my_batch_size = global_batch_sizes[rank]
    total_batch_size = sum(global_batch_sizes)
    # eval batches must match on every rank; smallest fits in every Mac's memory
    eval_batch_size = min(global_batch_sizes)
    # gradient accumulation (#24): each update sums grad_accum batches per Mac
    grad_accum = args.grad_accum
    tokens_per_iter = total_batch_size * grad_accum * context_size

    if rank == 0:
        if world_size > 1:
            print(f"---------------------------------------")
            print(f"--- Distributed Training Initialized ---")
            print(f"total Workers: {world_size}")
            print(f"Global Batch Sizes: {global_batch_sizes} (Total: {total_batch_size})")
            print(f"---------------------------------------")

    # set model directory
    model_dir = args.model_dir
    if model_dir is None:
        model_dir = Path(__file__).resolve().parent.parent / "model_dataset"  # <repo>/model_dataset
    path = Path(model_dir)

    # Load vocab and dataset:
    token_path = path / "tokens.json"
    train_path = path / "train.bin"
    valid_path = path / "valid.bin"
    test_path = path / "test.bin"
    log(f"Loading Data From: {model_dir}")

    # load dataset and tag verbose
    if world_size > 1:
        verbose = (world_size > 1 and rank == 0)
        train = Load(train_path, max_tokens=max_train_tokens, verbose=verbose)
        valid = Load(valid_path, verbose=verbose)
        test = Load(test_path, verbose=verbose)
    else:
        train = Load(train_path, max_tokens=max_train_tokens)
        valid = Load(valid_path)
        test = Load(test_path)

    raw_tokenizer = Tokenizer.from_file(str(token_path))  # convert Path object to str
    vocab_size = raw_tokenizer.get_vocab_size()
    start_id = raw_tokenizer.token_to_id("<START>")
    if start_id is None:
        raise ValueError(f"{token_path} has no <START> token; windows cannot be aligned to molecules (#28)")

    # for fine-tuning, load base model weights on rank 0 and broadcast architecture before model init
    init_weights = None
    if args.finetune_from:
        init_weights, init_arch = _load_finetune_header(args.finetune_from, vocab_size, rank, world_size)
        for key, from_model in init_arch.items():
            if getattr(args, key) != from_model:
                log(f"{key}: config {getattr(args, key)} -> {from_model} (from --finetune_from)")
            setattr(args, key, from_model)
        context_size = args.context_size
        # context_size feeds tokens_per_iter
        tokens_per_iter = total_batch_size * grad_accum * context_size
        log(f"Fine-tuning from {args.finetune_from}")

    mx.random.seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    # Initialize model:
    model = Transformer(vocab_size, args.num_layers, args.dim, args.num_heads, args.grad_checkpoint)

    # fp32 weights for the optimizer, model runs in bf16, update in place only, apply_update holds this dict
    master = model.trainable_parameters()
    dtype = getattr(mx, args.dtype)
    model.set_dtype(dtype)

    # for fine-tuning
    if args.finetune_from:
        _apply_finetune_weights(init_weights, master, model, dtype, args.finetune_from, rank, world_size)
        init_weights = None

    mx.eval(model.parameters(), master)
    # stored in every .safetensors header so inference.py can rebuild the model (#16)
    # (safetensors metadata must be strings)
    model_config = {k: str(v) for k, v in dict(vocab_size=vocab_size, num_layers=args.num_layers, dim=args.dim,
                                               num_heads=args.num_heads, context_size=context_size).items()}
    # embedding is tied to the output layer (#13), so quote it separately: the non-embedding count is
    # what model sizes are usually compared on, but the total is what actually sits in memory
    flat_params = tree_flatten(model.parameters())
    total_params = sum(x.size for _, x in flat_params)
    nparams = sum(x.size for k, x in flat_params if "embedding" not in k)
    resolve_run_schedule(
        args,
        len(train),
        tokens_per_iter,
        total_params=total_params,
        non_embedding_params=nparams,
        log_fn=log,
    )

    # -------------------------------------------------------------
    # NATIVE MLX LEARNING RATE SCHEDULER
    # -------------------------------------------------------------
    # learning_rate warmup, then cosine decay to 10% by num_iters
    lr_schedule = build_lr_schedule(args.learning_rate, args.num_iters, args.lr_warmup)

    # No weight decay on 1-D params (LayerNorm scales/shifts, biases); decay the 2-D matrices incl. embedding
    # Enable bias_correction=True so MLX AdamW matches standard AdamW / PyTorch torch.optim.AdamW
    optimizer = optim.MultiOptimizer(
        [optim.AdamW(learning_rate=lr_schedule, weight_decay=0.0, bias_correction=True),
         optim.AdamW(learning_rate=lr_schedule, weight_decay=args.weight_decay, bias_correction=True)],
        [lambda path, p: p.ndim < 2],
    )
    # create the optimizer state now, so the compiled update (below) sees it from the first call
    optimizer.init(master)

    # Resolve run folder without creating on disk yet; create only after preflight checks pass
    run_dir, resume_run_err = resolve_run_dir(
        path,
        args.resume_training,
        rank=rank,
        create=False,
        checkpoint_dir=args.checkpoint_dir,
        output_dir=args.output_dir,
    )

    # Preflight --resume_training BEFORE compile warmup & CSV/dir creation so all ranks abort cleanly on error
    resumed = None
    if args.resume_training:
        resumed = _preflight_resume(
            run_dir, resume_run_err, args.checkpoint_dir, model_config, master, optimizer, rank, world_size
        )

    if rank == 0 and run_dir is not None:
        run_dir.mkdir(parents=True, exist_ok=True)
        copy_tokenizer_to_run_dir(token_path, run_dir)
        print(f"Save Location: {run_dir}")

    # log data (created only after preflight succeeds so we never leave orphan run dirs)
    log_savepath = run_dir / "training_log.csv" if run_dir is not None else None
    # Initialize the CSV with headers if it doesn't exist (a resumed run prunes > start_iter below)
    if rank == 0 and not args.resume_training:
        init_training_log(log_savepath)

    # Define the gradient function OUTSIDE the compiled blocks
    loss_and_grad_fn = nn.value_and_grad(model, loss_fn)

    # Helper to safely pause the fast Mac on the CPU without triggering GPU timeouts
    # Skipped on CUDA: NCCL can't all_sum on the CPU stream and has no GPU timeout to avoid
    def cpu_sync():
        if dist.size() > 1 and not mx.cuda.is_available():
            current_dev = mx.default_device()
            mx.set_default_device(mx.cpu)
            try:
                mx.eval(mx.distributed.all_sum(mx.array([1.0])))
            finally:
                mx.set_default_device(current_dev)

    # 1. Compile ONLY the local forward/backward pass
    # model.state as inputs/outputs: read the current weights each call (otherwise compile freezes the step-0 weights)
    @partial(mx.compile, inputs=model.state, outputs=model.state)
    def local_compute(batch):
        loss, grads = loss_and_grad_fn(model, batch)
        return loss, grads

    # 2. Compile the local optimizer update
    # model + optimizer state as inputs/outputs, as above. The state objects must never be replaced
    # (e.g. on resume): the compiled function keeps reading the ones it captured here.
    update_state = [model.state, optimizer.state, master]

    @partial(mx.compile, inputs=update_state, outputs=update_state)
    def apply_update(grads):
        # update the fp32 master weights, then copy them into the (bf16) model
        grads = tree_map(lambda g: g.astype(mx.float32), grads)
        # Cap the global gradient norm at 1.0 to prevent loss spikes
        grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
        master.update(optimizer.apply_gradients(grads, master))
        model.update(tree_map(lambda p: p.astype(dtype), master))

    train_iterator = iterate_batches(global_batch_sizes, context_size, train, start_id, rank, world_size, seed)

    # --- WARM-UP & SYNC BARRIER ---
    if world_size > 1:
        # Peek Batch 0 for compile warmup, then chain it back so fresh runs train on [B0, B1, ...]
        if rank == 0:
            print("Pre-loading initial data chunk from disk...")
        first_batch = next(train_iterator)

        if rank == 0:
            print("Compiling local forward/backward pass...")

        # 1. Compile local compute
        dummy_loss, dummy_grads = local_compute(first_batch)
        mx.eval(dummy_loss, dummy_grads)

        # Wait for slow Mac to finish compiling local compute
        cpu_sync()

        if rank == 0:
            print("Compiling optimizer update...")

        # snapshot weights & optimizer state so compile warmup is a true no-op even when lr_warmup == 0
        saved_master = tree_map(lambda p: p, master)
        saved_opt_states = [tree_map(lambda v: v, opt.state) for opt in optimizer.optimizers]
        # compile the optimizer update with fp32 ZERO gradients (matching distributed fp32 reduced grads)
        apply_update(tree_map(lambda g: mx.zeros(g.shape, dtype=mx.float32), dummy_grads))
        mx.eval(dummy_loss, model.parameters(), optimizer.state, master)
        # restore weights & optimizer state in place (compiled apply_update holds these container refs, see #20)
        master.update(saved_master)
        model.update(tree_map(lambda p: p.astype(dtype), master))
        for opt, saved_state in zip(optimizer.optimizers, saved_opt_states):
            opt.state.clear()
            opt.state.update(saved_state)
        mx.eval(model.parameters(), optimizer.state, master)

        # Wait for slow Mac to finish compiling optimizer
        cpu_sync()

        train_iterator = itertools.chain([first_batch], train_iterator)
        if rank == 0:
            print("Sync complete. Starting training loop!")
    # ------------------------------

    # Set up our counters right before checkpoint restore & training loop
    total_global_tokens = 0
    losses = []
    best_val_loss = float("inf")
    patience_counter = 0
    early_stopped = False

    # -------------------------------------------------------------
    # CHECKPOINT INITIALIZATION
    # -------------------------------------------------------------
    checkpoint_interval = args.checkpoint_interval
    checkpoint_dir = args.checkpoint_dir or (run_dir / "checkpoints" if run_dir is not None else None)
    max_checkpoints = args.max_checkpoints
    start_iter = 0

    if rank == 0 and checkpoint_interval is not None:
        print(f"CHECKPOINTING ENABLED: every {checkpoint_interval} iterations to {checkpoint_dir}")

    # Reuse the preflight-loaded checkpoint (rank 0 only) and broadcast to all ranks.
    if args.resume_training:
        if rank == 0:
            ckpt_path, _, _, meta = resumed
            print(f"Resuming from {ckpt_path}")
            run = {"seed": seed, "global_batch_sizes": global_batch_sizes,
                   "context_size": context_size, "num_iters": args.num_iters, "grad_accum": grad_accum}
            for warning in format_resume_warnings(meta, run):
                print(warning)

        start_iter, total_global_tokens, best_val_loss, patience_counter = _apply_resume_checkpoint(
            resumed, master, model, optimizer, dtype, tokens_per_iter, rank, world_size, cpu_sync_fn=cpu_sync
        )
        resumed = None
        if rank == 0:
            if os.path.exists(log_savepath):
                prune_training_log(log_savepath, start_iter)
            else:
                init_training_log(log_savepath)

        # skip the batches the checkpointed run already used (data order is deterministic, #7)
        # ponytail: re-reads skipped chunks from disk (~seconds per 100k steps); seek straight to the chunk if slow
        for _ in range(start_iter * grad_accum):
            next(train_iterator)
        if rank == 0:
            print(f"Resumed at iteration {start_iter} ({total_global_tokens:,} tokens)")

    # record every setting this run used; a resume gets its own file (it may change e.g. num_iters)
    if rank == 0:
        write_args_json(run_dir, args, start_iter=start_iter)

    # Start stopwatch immediately before training so resume load/broadcast/skip doesn't skew throughput
    tic = time.perf_counter()
    for current_iter in range(start_iter, args.num_iters):
        batch = next(train_iterator)

        # 1. Run local computation (lazy: nothing runs until an eval)
        loss, grads = local_compute(batch)

        # gradient accumulation (#24): add grad_accum - 1 more batches, summed in fp32, then average
        if grad_accum > 1:
            grads = tree_map(lambda g: g.astype(mx.float32), grads)
            for _ in range(grad_accum - 1):
                # eval each batch, otherwise all their activations stay in memory at once
                mx.eval(loss, grads)
                micro_loss, micro_grads = local_compute(next(train_iterator))
                loss = loss + micro_loss
                grads = tree_map(lambda a, b: a + b.astype(mx.float32), grads, micro_grads)
            loss = loss / grad_accum
            grads = tree_map(lambda g: g / grad_accum, grads)

        if world_size > 1:
            # --- CRITICAL CPU BARRIER (Mac only) ---
            # Batch sizes / chips differ, so one Mac finishes its math before the other.
            # Finish this Mac's forward/backward first, then make the fast Mac wait HERE on the CPU stream,
            # instead of inside the GPU all-reduce below (avoids the macOS GPU timeout).
            # Skipped on CUDA: NCCL waits on the GPU normally (see cpu_sync function)
            if not mx.cuda.is_available():
                mx.eval(loss, grads)
                mx.eval(mx.distributed.all_sum(mx.array([0.0]), stream=mx.cpu))
            # ----------------------------

            # 2. Sync gradients across ranks in fp32 (Weighted Average)
            # Cast to fp32 before scaling/all-reduce so grad_accum==1 matches grad_accum>1 and PyTorch DDP
            if grad_accum == 1:
                grads = tree_map(lambda g: g.astype(mx.float32), grads)
            grads = tree_map(lambda x: x * (my_batch_size * world_size / total_batch_size), grads)
            grads = nn.average_gradients(grads)
            loss = mx.distributed.all_sum(loss * my_batch_size) / total_batch_size

        # 3. Apply the synced gradients locally; all-reduce + update + loss run in this one eval
        apply_update(grads)
        mx.eval(loss, model.parameters(), optimizer.state, master)

        # keep as an MLX array; converted to a number only at report time
        losses.append(loss)

        # Update the global token counter
        total_global_tokens += tokens_per_iter

        # Output reporting
        if (current_iter + 1) % args.steps_per_report == 0:
            train_loss = mx.stack(losses).mean().item()
            toc = time.perf_counter()

            # Calculate Speed (Tokens per Second)
            # len(losses) is the steps actually timed, which is NOT steps_per_report when an eval or a
            # checkpoint reset the clock mid-window (that inflated tok/s by the ratio between them)
            tokens_processed = tokens_per_iter * len(losses)
            time_taken = toc - tic
            tokens_per_sec = tokens_processed / time_taken

            # print based on number of connected devices
            if rank == 0:
                if not args.gpu:
                    device_name = "CPU"
                else:
                    device_name = "GPU" if mx.cuda.is_available() else "Mac"
                # Dynamically build the token breakdown for ALL connected devices
                mac_token_strings = []
                for i in range(world_size):
                    mac_tokens = global_batch_sizes[i] * grad_accum * context_size * (current_iter + 1)
                    mac_token_strings.append(f"{device_name}{i} Tokens: {mac_tokens:,}")

                # Join them together with a " | " separator
                all_macs_text = " | ".join(mac_token_strings)

                print(
                    f"Iter {current_iter + 1}: | "
                    f"Loss {train_loss:.3f} | "
                    f"Throughput: {tokens_per_sec:,.0f} tok/sec | "
                    f"Total Tokens: {total_global_tokens:,} | "
                    f"{all_macs_text}"
                )

                # Write to your CSV log
                append_training_log(log_savepath, current_iter + 1, "train", train_loss)

            losses = []
            tic = time.perf_counter()

        # validation: every rank gets the same val_loss, so they all agree on early stopping
        if (current_iter + 1) % steps_per_eval == 0:
            val_loss = eval_fn(model, valid, context_size, eval_batch_size, start_id, max_eval_batches,
                               rank, world_size)
            improved = val_loss < best_val_loss
            stop, best_val_loss, patience_counter = early_stopping(val_loss, best_val_loss, patience,
                                                                   patience_counter)
            if rank == 0:
                print(f"Iter {current_iter + 1}: | Val loss {val_loss:.3f} | Val ppl {safe_ppl(val_loss):.3f}")
                append_training_log(log_savepath, current_iter + 1, "val", val_loss)
                if improved:
                    best_savepath = run_dir / "model-best-validation.safetensors"
                    _save_safetensors_atomic(best_savepath, dict(tree_flatten(master)), metadata=model_config)
                    print(f"New best val loss. Model saved to {best_savepath}")
            if stop:
                early_stopped = True
                if rank == 0:
                    print(f"Early stopping: no improvement in {patience} validations.")
                break
            # don't count eval time in the next throughput report; losses resets with it so the
            # step count and the timed window stay in step
            losses = []
            tic = time.perf_counter()

        # checkpoint after validation so meta has this step's best_val_loss
        # iteration = steps completed; with the same seed/batch sizes it fixes the data position (#7)
        # also on the last step, so a finished run can be resumed / extended
        if checkpoint_interval is not None and ((current_iter + 1) % checkpoint_interval == 0
                                                or current_iter + 1 == args.num_iters):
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
                save_checkpoint(master, optimizer, meta, checkpoint_dir, model_config, max_checkpoints)
                print(f"Checkpoint saved after {total_time(start_time)}")
            # as after eval: the saved time isn't training time, and losses resets with the clock
            losses = []
            tic = time.perf_counter()

    # save final model params before any best-validation weight restore for test evaluation
    if rank == 0:
        model_params = dict(tree_flatten(master))
        model_savepath = run_dir / "model.safetensors"
        _save_safetensors_atomic(model_savepath, model_params, metadata=model_config)
        print(f"\nModel Saved to {model_savepath}")
        # Final model is separate from checkpoints (saved in checkpoints/). No overwriting.

    if args.eval_test:
        if early_stopped:
            best_savepath = run_dir / "model-best-validation.safetensors" if run_dir is not None else None
            has_best = bool(rank == 0 and best_savepath is not None and best_savepath.is_file())
            if world_size > 1:
                sync_stream = None if mx.cuda.is_available() else mx.cpu
                has_best = bool(int(mx.distributed.all_sum(
                    mx.array([1 if has_best else 0], dtype=mx.int64), stream=sync_stream
                ).item()) == 1)
            if has_best:
                best_weights = None
                if rank == 0:
                    best_weights, _ = load_init_weights(best_savepath)
                    print(f"Restoring best validation weights from {best_savepath} for test evaluation.")
                _apply_finetune_weights(
                    best_weights, master, model, dtype, str(best_savepath), rank, world_size
                )
                mx.eval(model.parameters(), master)
        test_loss = eval_fn(model, test, context_size, eval_batch_size, start_id, max_test_batches,
                            rank, world_size, desc="Testing")
        if rank == 0:
            print(f"Test loss {test_loss:.3f}, Test ppl {safe_ppl(test_loss):.3f}.")

    print_completion_banner(start_time, rank=rank, world_size=world_size, resumed=args.resume_training)


def run_cli(argv=None):
    """Parse CLI arguments, configure the MLX device, and run training."""
    start_time = time.time()
    args = parse_train_args(argv)

    # set device
    mx.set_default_device(mx.gpu if args.gpu else mx.cpu)
    print(f"GPU: {args.gpu}")

    main(args, start_time)


if __name__ == "__main__":
    run_cli()
