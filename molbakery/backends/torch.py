from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils import checkpoint as torch_checkpoint

from molbakery.backends import parse_model_metadata, resolve_dtype_from_map

BACKEND_NAME: str = "torch"

_DTYPE_MAP = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}

__all__ = [
    "BACKEND_NAME",
    "KVCache",
    "Attention",
    "TransformerBlock",
    "Transformer",
    "resolve_dtype",
    "resolve_device",
    "is_native_model",
    "load_model",
    "sample_next_tokens",
    "generate_batch",
    "_torch_butina",
    "butina",
]


class KVCache:
    """Preallocated per-layer KV cache for autoregressive decoding (external to Transformer weights)."""

    def __init__(self, step: int = 256):
        if isinstance(step, bool) or not isinstance(step, int) or step < 1:
            raise ValueError(f"KVCache step must be an integer >= 1, got {step!r}")
        self.keys: torch.Tensor | None = None
        self.values: torch.Tensor | None = None
        self.offset: int = 0
        self.step: int = step

    def update_and_fetch(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        prev = self.offset
        seq_len = keys.shape[2]
        if self.keys is None or (prev + seq_len) > self.keys.shape[2]:
            B, H, _, D = keys.shape
            n_steps = (self.step + seq_len - 1) // self.step
            new_k = torch.zeros((B, H, n_steps * self.step, D), dtype=keys.dtype, device=keys.device)
            new_v = torch.zeros((B, H, n_steps * self.step, D), dtype=values.dtype, device=values.device)
            if self.keys is not None:
                if prev < self.keys.shape[2]:
                    self.keys = self.keys[..., :prev, :]
                    self.values = self.values[..., :prev, :]
                self.keys = torch.cat([self.keys, new_k], dim=2)
                self.values = torch.cat([self.values, new_v], dim=2)
            else:
                self.keys, self.values = new_k, new_v
        self.offset += seq_len
        self.keys[..., prev:self.offset, :] = keys
        self.values[..., prev:self.offset, :] = values
        return self.keys[..., :self.offset, :], self.values[..., :self.offset, :]

    def broadcast_batch(self, batch_size: int) -> None:
        """Expand a B=1 prefilled prompt cache to batch_size independent lanes."""
        if self.keys is None or self.keys.shape[0] == batch_size:
            return
        if self.keys.shape[0] != 1:
            raise ValueError(f"broadcast_batch requires B=1 cache, got B={self.keys.shape[0]}")
        _, H, cap, D = self.keys.shape
        new_k = torch.zeros((batch_size, H, cap, D), dtype=self.keys.dtype, device=self.keys.device)
        new_v = torch.zeros((batch_size, H, cap, D), dtype=self.values.dtype, device=self.values.device)
        new_k[..., :self.offset, :] = self.keys[..., :self.offset, :].expand(batch_size, H, self.offset, D)
        new_v[..., :self.offset, :] = self.values[..., :self.offset, :].expand(batch_size, H, self.offset, D)
        self.keys = new_k
        self.values = new_v

    def filter(self, keep_indices: torch.Tensor) -> None:
        """Compact cache along the batch dimension to active lanes only."""
        if self.keys is not None:
            if not isinstance(keep_indices, torch.Tensor):
                keep_indices = torch.tensor(keep_indices, dtype=torch.long, device=self.keys.device)
            else:
                keep_indices = keep_indices.to(device=self.keys.device, dtype=torch.long)
            self.keys = self.keys.index_select(0, keep_indices)
            self.values = self.values.index_select(0, keep_indices)


class Attention(nn.Module):
    """Multi-head self-attention with split-half RoPE matching molbakery.train_model.Attention."""

    def __init__(self, dims: int, num_heads: int):
        super().__init__()
        if dims % num_heads != 0:
            raise ValueError(f"dims ({dims}) must be divisible by num_heads ({num_heads})")
        head_dim = dims // num_heads
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim ({head_dim}) must be even for RoPE")
        self.num_heads = num_heads
        self._head_dim = head_dim
        self.query_proj = nn.Linear(dims, dims, bias=False)
        self.key_proj = nn.Linear(dims, dims, bias=False)
        self.value_proj = nn.Linear(dims, dims, bias=False)
        self.out_proj = nn.Linear(dims, dims, bias=False)
        # Plain (non-buffer) fp32 cache: absent from state_dict() and immune to model.to(dtype=...)
        self._rope_inv_freq: torch.Tensor | None = None

    def _get_inv_freq(self, device: torch.device) -> torch.Tensor:
        inv_freq = self._rope_inv_freq
        if inv_freq is None or inv_freq.device != device:
            # Create outside inference_mode so the cached tensor remains safe for later autograd runs
            with torch.inference_mode(False), torch.no_grad():
                inv_freq = 1.0 / (
                    10000.0
                    ** (torch.arange(0, self._head_dim, 2, device=device, dtype=torch.float32) / self._head_dim)
                )
            self._rope_inv_freq = inv_freq
        return inv_freq

    def _apply_rope(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        """Apply split-half RoPE (traditional=False, base=10000) in fp32 and cast back to x.dtype."""
        L = x.shape[2]
        half = self._head_dim // 2
        inv_freq = self._get_inv_freq(x.device)
        positions = offset + torch.arange(L, device=x.device, dtype=torch.float32)
        freqs = positions.unsqueeze(1) * inv_freq.unsqueeze(0)  # (L, half)
        cos = torch.cos(freqs)[None, None, :, :]
        sin = torch.sin(freqs)[None, None, :, :]

        x_f = x.float()
        x1 = x_f[..., :half]
        x2 = x_f[..., half:]
        rotated = torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
        return rotated.to(dtype=x.dtype)

    def forward(self, x: torch.Tensor, cache: KVCache | None = None) -> torch.Tensor:
        B, L, D = x.shape
        # (B, L, D) -> (B, heads, L, head_dim)
        q = self.query_proj(x).reshape(B, L, self.num_heads, self._head_dim).transpose(1, 2)
        k = self.key_proj(x).reshape(B, L, self.num_heads, self._head_dim).transpose(1, 2)
        v = self.value_proj(x).reshape(B, L, self.num_heads, self._head_dim).transpose(1, 2)
        scale = q.shape[-1] ** -0.5

        if cache is None:
            q = self._apply_rope(q, offset=0)
            k = self._apply_rope(k, offset=0)
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=None, dropout_p=0.0, is_causal=True, scale=scale
            )
        else:
            prev_offset = cache.offset
            q = self._apply_rope(q, offset=prev_offset)
            k = self._apply_rope(k, offset=prev_offset)
            k, v = cache.update_and_fetch(k, v)
            if L == 1:
                out = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=scale
                )
            elif prev_offset == 0:
                out = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=None, dropout_p=0.0, is_causal=True, scale=scale
                )
            else:
                # Multi-token cached forward (chunked prefill): explicit lower-triangular causal mask
                q_pos = torch.arange(prev_offset, prev_offset + L, device=q.device).unsqueeze(1)
                k_pos = torch.arange(prev_offset + L, device=q.device).unsqueeze(0)
                attn_mask = k_pos <= q_pos  # (L, prev_offset + L), True = attend
                out = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=False, scale=scale
                )

        return self.out_proj(out.transpose(1, 2).reshape(B, L, D))


class TransformerBlock(nn.Module):
    """Pre-norm decoder block matching molbakery.train_model.TransformerBlock."""

    def __init__(self, dims: int, num_heads: int):
        super().__init__()
        self.attention = Attention(dims, num_heads)
        self.ln1 = nn.LayerNorm(dims, eps=1e-5)
        self.ln2 = nn.LayerNorm(dims, eps=1e-5)
        self.linear1 = nn.Linear(dims, 4 * dims)
        self.linear2 = nn.Linear(4 * dims, dims)

    def forward(self, x: torch.Tensor, cache: KVCache | None = None) -> torch.Tensor:
        x = x + self.attention(self.ln1(x), cache=cache)
        return x + self.linear2(F.relu(self.linear1(self.ln2(x))))


class Transformer(nn.Module):
    """
    Causal SAFE Transformer matching molbakery.train_model.Transformer math and exact
    3 + 12*L flat safetensors key layout (weight-tied output projection via F.linear).
    """

    def __init__(
        self,
        vocab_size: int,
        num_layers: int,
        dims: int,
        num_heads: int,
        checkpoint: bool = False,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, dims)
        # Match mlx.nn.Embedding init N(0, 1/sqrt(dims)) so weight-tied logits start with O(1) variance
        # rather than O(dims) self-dot-product explosion at step 0.
        nn.init.normal_(self.embedding.weight, mean=0.0, std=dims**-0.5)
        self.layers = nn.ModuleList([TransformerBlock(dims, num_heads) for _ in range(num_layers)])
        self.checkpoint = checkpoint
        self.ln = nn.LayerNorm(dims, eps=1e-5)

    def make_cache(self, step: int = 256) -> list[KVCache]:
        """Create one external KVCache per layer without adding attributes to the module."""
        return [KVCache(step=step) for _ in self.layers]

    def forward(
        self,
        x: torch.Tensor,
        cache: list[KVCache] | None = None,
        last_only: bool = False,
    ) -> torch.Tensor:
        x = self.embedding(x)
        if cache is None:
            for layer in self.layers:
                if self.checkpoint and self.training:
                    x = torch_checkpoint.checkpoint(layer, x, use_reentrant=False)
                else:
                    x = layer(x)
        else:
            if len(cache) != len(self.layers):
                raise ValueError(f"Expected {len(self.layers)} KV caches, got {len(cache)}")
            for layer, layer_cache in zip(self.layers, cache):
                x = layer(x, cache=layer_cache)
        if last_only:
            x = x[:, -1:, :]
        x = self.ln(x)
        # Output projection tied to input embedding (no separate lm_head parameter)
        return F.linear(x, self.embedding.weight)


def resolve_dtype(dtype: Any):
    """Validate optional inference dtype (None keeps fp32 weights as loaded)."""
    return resolve_dtype_from_map(dtype, _DTYPE_MAP)


def _is_mps_available() -> bool:
    return bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())


def resolve_device(device: str | torch.device | None = None) -> str:
    """Resolve and validate the PyTorch execution device ('gpu', 'cuda', 'cuda:N', 'mps', or 'cpu')."""
    if device is None:
        if torch.cuda.is_available():
            return "cuda"
        if _is_mps_available():
            return "mps"
        return "cpu"

    if isinstance(device, torch.device):
        raw = str(device)
    elif isinstance(device, str):
        raw = device
    else:
        raise ValueError(
            f"Unsupported PyTorch device {device!r}; choose 'gpu', 'cpu', 'mps', 'cuda', 'cuda:<index>', or None"
        )

    key = raw.strip().lower()
    if key == "cpu":
        return "cpu"
    if key == "gpu":
        if torch.cuda.is_available():
            return "cuda"
        if _is_mps_available():
            return "mps"
        raise ValueError(
            "PyTorch device 'gpu' was requested, but neither CUDA nor MPS is available on this machine; "
            "use device='cpu' or device=None"
        )
    if key in ("mps", "mps:0"):
        if not _is_mps_available():
            raise ValueError(
                f"PyTorch device {device!r} was requested, but MPS is not available on this machine"
            )
        return "mps"
    if key == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("PyTorch device 'cuda' was requested, but CUDA is not available on this machine")
        return "cuda"
    if key.startswith("cuda:"):
        idx_str = key[5:]
        if not idx_str.isdigit():
            raise ValueError(
                f"Unsupported PyTorch device {device!r}; choose 'gpu', 'cpu', 'mps', 'cuda', 'cuda:<index>', or None"
            )
        idx = int(idx_str)
        if not torch.cuda.is_available():
            raise ValueError(
                f"PyTorch device {device!r} was requested, but CUDA is not available on this machine"
            )
        count = torch.cuda.device_count()
        if idx >= count:
            raise ValueError(
                f"PyTorch device {device!r} was requested, but only {count} CUDA device(s) are available"
            )
        return f"cuda:{idx}"

    raise ValueError(
        f"Unsupported PyTorch device {device!r}; choose 'gpu', 'cpu', 'mps', 'cuda', 'cuda:<index>', or None"
    )


def is_native_model(model: Any) -> bool:
    """Return True if model is a native PyTorch Transformer."""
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
    Strictly load a .safetensors Transformer checkpoint on PyTorch, validating metadata, exact key
    set, and tensor shapes before applying optional post-load dtype casting and device transfer.
    """
    target_dtype = resolve_dtype(dtype)
    resolved_device = resolve_device(device)

    try:
        from safetensors import safe_open
    except ImportError as exc:
        raise ImportError(
            "Loading checkpoints with the PyTorch backend requires 'safetensors'. "
            'Install it with `pip install "molbakery[torch]"`.'
        ) from exc

    if verbose:
        print(f"Loading weights from {model_path}...")

    with safe_open(str(model_path), framework="pt", device="cpu") as f:
        num_layers, dim, num_heads, context_size = parse_model_metadata(
            f.metadata(), model_path, vocab_size
        )

        if verbose:
            print(
                f"Initializing Model: vocab_size={vocab_size}, num_layers={num_layers}, dim={dim}, "
                f"num_heads={num_heads}..."
            )
        model = Transformer(vocab_size, num_layers, dim, num_heads, checkpoint=False)

        file_keys = set(f.keys())
        expected = model.state_dict()
        expected_keys = set(expected.keys())
        missing_weights = sorted(expected_keys - file_keys)
        extra_weights = sorted(file_keys - expected_keys)
        if missing_weights or extra_weights:
            parts = []
            if missing_weights:
                parts.append(f"missing keys: {missing_weights}")
            if extra_weights:
                parts.append(f"unexpected keys: {extra_weights}")
            raise ValueError(f"Weight key mismatch in {model_path}: {'; '.join(parts)}")

        state_dict: dict[str, torch.Tensor] = {}
        shape_errors: list[str] = []
        for k in expected:
            tensor = f.get_tensor(k)
            if tuple(tensor.shape) != tuple(expected[k].shape):
                shape_errors.append(f"{k}: expected {tuple(expected[k].shape)}, got {tuple(tensor.shape)}")
            state_dict[k] = tensor
        if shape_errors:
            raise ValueError(f"Weight shape mismatch in {model_path}: {'; '.join(shape_errors)}")

    # Strict weight loading first; apply optional dtype cast and device move strictly afterwards
    model.load_state_dict(state_dict, strict=True)
    if target_dtype is not None:
        model.to(dtype=target_dtype)
    model.to(device=resolved_device)
    model.eval()
    return model, context_size, resolved_device


def sample_next_tokens(next_token_logits: torch.Tensor, temp: float) -> torch.Tensor:
    """Sample next token IDs with shape [B, 1] (torch.long). Uses argmax when temp == 0 or 1/temp overflows fp32."""
    if temp == 0 or (1.0 / temp) > 1e38:
        return torch.argmax(next_token_logits, dim=-1, keepdim=True)
    logits_f = next_token_logits.float()
    max_v = logits_f.amax(dim=-1, keepdim=True)
    # Guard rows with +inf (e.g. float16 overflow), all -inf, or NaN without GPU-CPU sync
    bad_row = (~torch.isfinite(max_v)) | torch.isnan(logits_f).any(dim=-1, keepdim=True)
    safe_max = torch.where(bad_row, torch.zeros_like(max_v), max_v)
    shifted = torch.where(bad_row, torch.zeros_like(logits_f), logits_f - safe_max)
    probs = torch.softmax(shifted / temp, dim=-1)
    sampled = torch.multinomial(probs, num_samples=1)
    fallback = torch.argmax(
        torch.nan_to_num(logits_f, nan=-float("inf"), posinf=float("inf"), neginf=-float("inf")),
        dim=-1,
        keepdim=True,
    )
    return torch.where(bad_row, fallback, sampled)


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
    and active-slot cache compaction once at least half of active lanes have finished.
    """
    sampler = sample_next_tokens if sample_fn is None else sample_fn
    finished_mask = [False] * batch_size
    batch_generated_tokens: list[list[int]] = [[] for _ in range(batch_size)]
    if max_new_tokens <= 0:
        return batch_generated_tokens, finished_mask

    device = model.embedding.weight.device
    with torch.inference_mode():
        # Grow incrementally from 64 slots (or prompt length) instead of reserving full context_size up front
        kv_step = min(max(1, int(context_size)), max(64, len(base_prompt)))
        cache = model.make_cache(step=kv_step)
        prompt_t = torch.tensor([base_prompt], dtype=torch.long, device=device)
        prefill_logits = model(prompt_t, cache=cache, last_only=True)  # [1, 1, V]
        first_logits = prefill_logits[:, -1, :].expand(batch_size, prefill_logits.shape[-1]).contiguous()
        pending_tokens = sampler(first_logits, temp)  # [B, 1]
        for layer_cache in cache:
            layer_cache.broadcast_batch(batch_size)

        active_orig_idx = list(range(batch_size))
        for step in range(max_new_tokens):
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

            if not keep_local or step + 1 >= max_new_tokens:
                break

            # Compact KV cache & batch tensors once at least half of active lanes have finished
            if len(keep_local) <= len(active_orig_idx) // 2:
                keep_t = torch.tensor(keep_local, dtype=torch.long, device=device)
                for layer_cache in cache:
                    layer_cache.filter(keep_t)
                pending_tokens = pending_tokens.to(device=device, dtype=torch.long).index_select(0, keep_t)
                active_orig_idx = [active_orig_idx[j] for j in keep_local]
            else:
                pending_tokens = pending_tokens.to(device=device, dtype=torch.long)

            logits = model(pending_tokens, cache=cache, last_only=True)
            pending_tokens = sampler(logits[:, -1, :], temp)

    return batch_generated_tokens, finished_mask


def _is_oom_error(exc: BaseException) -> bool:
    """Return True if exc represents a CUDA/MPS/PyTorch out-of-memory error."""
    cuda_oom = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None)
    if isinstance(cuda_oom, type) and isinstance(exc, cuda_oom):
        return True
    torch_oom = getattr(torch, "OutOfMemoryError", None)
    if isinstance(torch_oom, type) and isinstance(exc, torch_oom):
        return True
    return "out of memory" in str(exc).lower()


def _empty_device_cache(target_device: str) -> None:
    """Release cached allocator blocks on CUDA or MPS after an OOM fallback."""
    if target_device.startswith("cuda") and hasattr(torch.cuda, "empty_cache"):
        torch.cuda.empty_cache()
    elif target_device.startswith("mps") and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()


def _extract_tile_hits(
    fp_i: torch.Tensor,
    bits_i: torch.Tensor,
    fp_j: torch.Tensor,
    bits_j: torch.Tensor,
    *,
    i: int,
    j: int,
    cutoff_f: float,
    target_device: str,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Evaluate one strict lower-triangle Tanimoto tile on GPU and return compact CPU int32 hit coords."""
    intersections = fp_i @ fp_j.T
    union = bits_i + bits_j.T - intersections
    dist = 1.0 - intersections / union.clamp_min(1.0)
    hit_mask = dist <= cutoff_f
    if i == j:
        bi = fp_i.shape[0]
        idx_b = torch.arange(bi, device=target_device)
        hit_mask = hit_mask & (idx_b[:, None] > idx_b[None, :])
    coords = torch.nonzero(hit_mask, as_tuple=False)
    if coords.numel() == 0:
        return None
    coords_np = coords.to(device="cpu", dtype=torch.int32).numpy()
    rows = (coords_np[:, 0] + i).astype(np.int32, copy=False)
    cols = (coords_np[:, 1] + j).astype(np.int32, copy=False)
    return rows, cols


def _to_fp32_tensor(data: np.ndarray | torch.Tensor, *, device: str | None = None) -> torch.Tensor:
    """Convert a NumPy array (including negative-stride slices) or Tensor to a float32 Tensor."""
    if isinstance(data, torch.Tensor):
        src = data.detach()
    else:
        src = np.ascontiguousarray(data, dtype=np.float32)
    return torch.as_tensor(src, dtype=torch.float32, device=device)


def _scan_lower_triangle_tiles(
    *,
    n: int,
    chunk_sz: int,
    target_device: str,
    cutoff_f: float,
    fetch_tile: Callable[[int, int], tuple[torch.Tensor, torch.Tensor]],
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Scan strict lower-triangle (i, j) tiles using fetch_tile(start, end) -> (fp_tile, bits_tile)."""
    row_chunks: list[np.ndarray] = []
    col_chunks: list[np.ndarray] = []
    for i in range(0, n, chunk_sz):
        end_i = min(i + chunk_sz, n)
        fp_i, bits_i = fetch_tile(i, end_i)
        for j in range(0, i + 1, chunk_sz):
            end_j = min(j + chunk_sz, n)
            fp_j, bits_j = (fp_i, bits_i) if i == j else fetch_tile(j, end_j)
            hits = _extract_tile_hits(
                fp_i,
                bits_i,
                fp_j,
                bits_j,
                i=i,
                j=j,
                cutoff_f=cutoff_f,
                target_device=target_device,
            )
            if hits is not None:
                row_chunks.append(hits[0])
                col_chunks.append(hits[1])
    return row_chunks, col_chunks


def _scan_tiles_resident(
    fingerprints: np.ndarray | torch.Tensor,
    *,
    n: int,
    chunk_sz: int,
    cutoff_f: float,
    target_device: str,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Upload full float32 fingerprints to GPU once and scan strict lower-triangle tiles in VRAM."""
    with torch.inference_mode():
        fps_gpu = _to_fp32_tensor(fingerprints, device=target_device)
        bits_gpu = fps_gpu.sum(dim=1, keepdim=True)
        return _scan_lower_triangle_tiles(
            n=n,
            chunk_sz=chunk_sz,
            target_device=target_device,
            cutoff_f=cutoff_f,
            fetch_tile=lambda start, end: (fps_gpu[start:end], bits_gpu[start:end]),
        )


def _scan_tiles_streaming(
    fingerprints: np.ndarray | torch.Tensor,
    *,
    n: int,
    chunk_sz: int,
    cutoff_f: float,
    target_device: str,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Bounded-VRAM OOM fallback: stream only the active (i, j) tiles to GPU per iteration."""
    with torch.inference_mode():
        fps_host = fingerprints.detach().to(device="cpu") if isinstance(fingerprints, torch.Tensor) else fingerprints
        bits_cpu = torch.empty((n, 1), dtype=torch.float32)
        for k in range(0, n, chunk_sz):
            end_k = min(k + chunk_sz, n)
            bits_cpu[k:end_k] = _to_fp32_tensor(fps_host[k:end_k]).sum(dim=1, keepdim=True)
        return _scan_lower_triangle_tiles(
            n=n,
            chunk_sz=chunk_sz,
            target_device=target_device,
            cutoff_f=cutoff_f,
            fetch_tile=lambda start, end: (
                _to_fp32_tensor(fps_host[start:end], device=target_device),
                bits_cpu[start:end].to(device=target_device),
            ),
        )


# Direct PyTorch CUDA/MPS port of mlx-mol-cluster's GPU Taylor-Butina algorithm (mlx_cluster.butina).
# Invoked only when PyTorch GPU clustering ("torch-cuda" / "torch-mps") is active in molbakery.decoys.
def _torch_butina(
    fingerprints: np.ndarray | torch.Tensor,
    cutoff: float = 0.2,
    chunk_size: int = 5000,
    reordering: bool = False,
    device: str | None = None,
) -> list[tuple[int, ...]]:
    """
    Cluster 2D binary molecular fingerprints using GPU-accelerated Taylor-Butina clustering
    on PyTorch CUDA or MPS, matching ``mlx_cluster.butina`` and RDKit ``Butina.ClusterData`` 1:1.

    Evaluates only the strict lower triangle of the pairwise Tanimoto distance matrix in bounded
    ``chunk_size x chunk_size`` tiles, keeping fingerprints GPU-resident when VRAM allows and
    automatically falling back to bounded-VRAM tile streaming on out-of-memory errors.
    """
    if not isinstance(fingerprints, (np.ndarray, torch.Tensor)):
        raise TypeError(
            f"fingerprints must be a 2D numpy.ndarray or torch.Tensor, got {type(fingerprints).__name__}!"
        )
    if fingerprints.ndim != 2:
        raise ValueError(
            f"fingerprints must be a 2D array/tensor of shape (n_mols, n_bits), got shape {tuple(fingerprints.shape)}!"
        )
    if isinstance(cutoff, bool) or not isinstance(cutoff, (int, float, np.floating, np.integer)):
        raise ValueError(f"cutoff must be a float in [0.0, 1.0], got {cutoff!r}!")
    cutoff_f = float(cutoff)
    if not math.isfinite(cutoff_f) or cutoff_f < 0.0 or cutoff_f > 1.0:
        raise ValueError(f"cutoff must be in [0.0, 1.0], got {cutoff}!")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, (int, np.integer)) or chunk_size < 1:
        raise ValueError(f"chunk_size must be an integer >= 1, got {chunk_size!r}!")
    chunk_sz = int(chunk_size)

    target_device = resolve_device(device)

    n = int(fingerprints.shape[0])
    if n == 0:
        return []
    if n == 1:
        return [(0,)]
    if cutoff_f == 1.0:
        return [(n - 1, *range(n - 1))]

    need_streaming = False
    try:
        row_chunks, col_chunks = _scan_tiles_resident(
            fingerprints,
            n=n,
            chunk_sz=chunk_sz,
            cutoff_f=cutoff_f,
            target_device=target_device,
        )
    except RuntimeError as exc:
        if not _is_oom_error(exc):
            raise
        need_streaming = True

    if need_streaming:
        _empty_device_cache(target_device)
        row_chunks, col_chunks = _scan_tiles_streaming(
            fingerprints,
            n=n,
            chunk_sz=chunk_sz,
            cutoff_f=cutoff_f,
            target_device=target_device,
        )

    if not row_chunks:
        return [(idx,) for idx in range(n - 1, -1, -1)]

    # Lazy import avoids top-level circular dependency between backends.torch and decoys
    from molbakery.decoys import _build_symmetric_csr, _butina_from_csr

    indptr, indices = _build_symmetric_csr(row_chunks, col_chunks, n)
    return _butina_from_csr(indptr, indices, reordering=bool(reordering))


butina = _torch_butina
