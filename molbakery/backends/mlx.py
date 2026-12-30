from __future__ import annotations

import contextlib
import weakref
from pathlib import Path
from typing import Any, Callable

import mlx.core as mx

from molbakery.backends import parse_model_metadata, resolve_dtype_from_map
from molbakery.train_model import Transformer

BACKEND_NAME: str = "mlx"

_DTYPE_MAP = {
    "float32": mx.float32,
    "bfloat16": mx.bfloat16,
    "float16": mx.float16,
}

# Per-model execution device registry (avoids mutating global mx.default_device() or nn.Module keys).
_MODEL_DEVICES: dict[int, tuple[weakref.ref, Any]] = {}

__all__ = [
    "BACKEND_NAME",
    "Transformer",
    "resolve_dtype",
    "resolve_device",
    "is_native_model",
    "load_model",
    "sample_next_tokens",
    "generate_batch",
]


def _cleanup_model_device(key: int, expected_ref: weakref.ref) -> None:
    entry = _MODEL_DEVICES.get(key)
    if entry is not None and entry[0] is expected_ref:
        _MODEL_DEVICES.pop(key, None)


def _register_model_device(model: Transformer, device_name: str) -> None:
    dev_type = mx.gpu if device_name == "gpu" else mx.cpu
    key = id(model)
    ref = weakref.ref(model)
    _MODEL_DEVICES[key] = (ref, dev_type)
    weakref.finalize(model, _cleanup_model_device, key, ref)


def _device_context(model: Any):
    entry = _MODEL_DEVICES.get(id(model))
    if entry is not None:
        ref, dev_type = entry
        if ref() is model:
            return mx.stream(dev_type)
    return contextlib.nullcontext()


def _is_gpu_available() -> bool:
    if hasattr(mx, "is_available"):
        return bool(mx.is_available(mx.gpu))
    if hasattr(mx, "metal") and mx.metal.is_available():
        return True
    if hasattr(mx, "cuda") and mx.cuda.is_available():
        return True
    return mx.default_device().type == mx.DeviceType.gpu


def resolve_dtype(dtype: Any):
    """Validate optional inference dtype (None keeps fp32 weights as loaded)."""
    return resolve_dtype_from_map(dtype, _DTYPE_MAP)


def resolve_device(device: str | None = None) -> str:
    """Resolve and validate the MLX execution device ('gpu' or 'cpu')."""
    if device is None:
        return "gpu" if mx.default_device().type == mx.DeviceType.gpu else "cpu"
    if not isinstance(device, str):
        raise ValueError(f"Unsupported MLX device {device!r}; choose 'gpu', 'cpu', or None")
    key = device.strip().lower()
    if key == "gpu":
        if not _is_gpu_available():
            raise ValueError(
                "MLX device 'gpu' was requested, but no MLX GPU is available on this machine; "
                "use device='cpu' or device=None"
            )
        return "gpu"
    if key == "cpu":
        return "cpu"
    if key in ("mps", "mps:0", "cuda") or key.startswith("cuda:"):
        raise ValueError(
            f"Unsupported MLX device {device!r}; MLX accepts 'gpu', 'cpu', or None "
            f"(pass backend='torch' to target PyTorch device {device!r})"
        )
    raise ValueError(f"Unsupported MLX device {device!r}; choose 'gpu', 'cpu', or None")


def is_native_model(model: Any) -> bool:
    """Return True if model is a native MLX Transformer."""
    return isinstance(model, Transformer)


def load_model(
    model_path: str | Path,
    vocab_size: int,
    *,
    dtype: Any = None,
    device: str | None = None,
    verbose: bool = False,
) -> tuple[Transformer, int, str]:
    """
    Strictly load a .safetensors Transformer checkpoint on MLX, validating metadata and weights
    before applying optional post-load dtype casting.
    """
    target_dtype = resolve_dtype(dtype)
    resolved_device = resolve_device(device)

    if verbose:
        print(f"Loading weights from {model_path}...")
    file_weights, config = mx.load(str(model_path), return_metadata=True)
    num_layers, dim, num_heads, context_size = parse_model_metadata(config, model_path, vocab_size)

    if verbose:
        print(
            f"Initializing Model: vocab_size={vocab_size}, num_layers={num_layers}, dim={dim}, "
            f"num_heads={num_heads}..."
        )

    target_dev_type = mx.gpu if resolved_device == "gpu" else mx.cpu
    with mx.stream(target_dev_type):
        model = Transformer(vocab_size, num_layers, dim, num_heads, checkpoint=False)
        # strict: errors on missing/extra/mis-shaped weights instead of loading silently
        model.load_weights(list(file_weights.items()))
        if target_dtype is not None:
            model.set_dtype(target_dtype)
        model.eval()
        mx.eval(model.parameters())

    _register_model_device(model, resolved_device)
    return model, context_size, resolved_device


def sample_next_tokens(next_token_logits: mx.array, temp: float) -> mx.array:
    """Sample next token IDs with shape [B, 1]. Uses argmax when temp == 0 or 1/temp overflows fp32."""
    if temp == 0 or (1.0 / temp) > 1e38:
        return mx.argmax(next_token_logits, axis=-1, keepdims=True)
    # Cast to fp32 and subtract row max before scaling so float16 logits never overflow to +/-inf/NaN.
    logits_f32 = next_token_logits.astype(mx.float32)
    max_v = mx.max(logits_f32, axis=-1, keepdims=True)
    shifted = logits_f32 - mx.where(mx.isfinite(max_v), max_v, mx.zeros_like(max_v))
    scaled_logits = shifted * (1.0 / temp)
    return mx.random.categorical(scaled_logits, num_samples=1)


# Adaptive KVCache sizing thresholds for MLX Metal async_eval buffer donation.
# Below the backpressure threshold (~480 MiB total / 32 MiB per tensor, or 768 MiB total),
# overlapping async_eval prevents SliceUpdate in-place donation and copies the full allocated
# capacity each step, so small incremental steps (16) avoid copying unused tail slots.
_KV_SMALL_STEP: int = 16
_KV_MEDIUM_STEP: int = 96
_KV_DONATE_STEP: int = 160
_KV_DONATE_TOTAL_BYTES: int = 480 * 1024 * 1024
_KV_DONATE_TENSOR_BYTES: int = 32 * 1024 * 1024
_KV_DONATE_FORCE_TOTAL_BYTES: int = 768 * 1024 * 1024


def _kv_donates_under_async(total_bytes: int, tensor_bytes: int) -> bool:
    """Return True when a KV allocation crosses MLX Metal's backpressure threshold for in-place donation."""
    return total_bytes >= _KV_DONATE_FORCE_TOTAL_BYTES or (
        total_bytes >= _KV_DONATE_TOTAL_BYTES and tensor_bytes >= _KV_DONATE_TENSOR_BYTES
    )


def _choose_kv_cache_step(
    model: Any,
    batch_size: int,
    context_size: int,
    *,
    prompt_len: int = 1,
) -> int:
    """
    Choose an initial KVCache allocation step from (num_layers, batch_size, dim, dtype) that keeps
    mx.async_eval pipelining intact while avoiding full-buffer KV copies on small/medium batches
    and cutting peak memory on large batches.
    """
    ctx = max(1, int(context_size))
    layers = getattr(model, "layers", None)
    if not layers or batch_size < 1:
        return ctx

    ln_w = getattr(getattr(model, "ln", None), "weight", None)
    emb_w = getattr(getattr(model, "embedding", None), "weight", None)
    if ln_w is not None and ln_w.ndim == 1:
        dim = int(ln_w.shape[0])
        elem_bytes = int(ln_w.dtype.size)
    elif emb_w is not None and emb_w.ndim == 2:
        dim = int(emb_w.shape[1])
        elem_bytes = int(emb_w.dtype.size)
    else:
        return ctx

    num_layers = len(layers)
    tensor_bytes_per_slot = int(batch_size) * dim * elem_bytes
    total_bytes_per_slot = 2 * num_layers * tensor_bytes_per_slot

    if not _kv_donates_under_async(total_bytes_per_slot * ctx, tensor_bytes_per_slot * ctx):
        return min(ctx, _KV_SMALL_STEP)

    for cand in (_KV_MEDIUM_STEP, _KV_DONATE_STEP):
        if prompt_len <= cand < ctx and _kv_donates_under_async(
            total_bytes_per_slot * cand, tensor_bytes_per_slot * cand
        ):
            return cand
    return ctx


def generate_batch(
    model: Transformer,
    base_prompt: list[int],
    *,
    batch_size: int,
    max_new_tokens: int,
    temp: float,
    end_id: int,
    context_size: int,
    sample_fn: Callable | None = None,
) -> tuple[list[list[int]], list[bool]]:
    """
    Generate one batch of token-ID completions using external KV caching, shared B=1 prompt prefill,
    mx.async_eval pipelining, and active-slot cache compaction once at least half of active lanes finish.
    """
    sampler = sample_next_tokens if sample_fn is None else sample_fn
    finished_mask = [False] * batch_size
    batch_generated_tokens: list[list[int]] = [[] for _ in range(batch_size)]
    if max_new_tokens <= 0:
        return batch_generated_tokens, finished_mask

    with _device_context(model):
        kv_step = _choose_kv_cache_step(model, batch_size, context_size, prompt_len=len(base_prompt))
        cache = model.make_cache(step=kv_step)
        prompt_arr = mx.array([base_prompt], dtype=mx.int32)
        prefill_logits = model(prompt_arr, cache=cache, last_only=True)  # [1, 1, V]
        first_logits = mx.broadcast_to(prefill_logits[:, -1, :], (batch_size, prefill_logits.shape[-1]))
        pending_tokens = sampler(first_logits, temp)  # [B, 1]
        for layer_cache in cache:
            layer_cache.broadcast_batch(batch_size)
        mx.async_eval(pending_tokens)

        active_orig_idx = list(range(batch_size))
        for step in range(max_new_tokens):
            next_tokens = None
            if step + 1 < max_new_tokens:
                logits = model(pending_tokens, cache=cache, last_only=True)
                next_tokens = sampler(logits[:, -1, :], temp)
                mx.async_eval(next_tokens)

            next_vals = pending_tokens.tolist()
            keep_local = []
            for local_i, val in enumerate(next_vals):
                orig_i = active_orig_idx[local_i]
                if finished_mask[orig_i]:
                    continue
                token_id = val[0]
                if token_id == end_id:
                    finished_mask[orig_i] = True
                else:
                    batch_generated_tokens[orig_i].append(token_id)
                    keep_local.append(local_i)

            if not keep_local or next_tokens is None:
                break

            # Compact KV cache & batch tensors once at least half of active lanes have finished
            if len(keep_local) <= len(active_orig_idx) // 2:
                keep_mx = mx.array(keep_local, dtype=mx.int32)
                for layer_cache in cache:
                    layer_cache.filter(keep_mx)
                next_tokens = next_tokens[keep_mx]
                active_orig_idx = [active_orig_idx[j] for j in keep_local]

            pending_tokens = next_tokens

    return batch_generated_tokens, finished_mask
