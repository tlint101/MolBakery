"""Taylor-Butina diversity clustering across mlx-mol-cluster, PyTorch CUDA/MPS, and tiled NumPy CPU."""

from __future__ import annotations

import heapq
import importlib.util
import math
from typing import Any, Sequence

import numpy as np
from rdkit import DataStructs

from .properties import (
    _normalize_device_hint,
    _pack_fingerprints,
    _unpack_fingerprints,
)


def _has_mlx_cluster() -> bool:
    """
    Check whether the mlx-mol-cluster package (mlx_cluster) is installed and MLX is usable
    in this process (preventing headless macOS Metal SIGABRTs).
    :return: bool
        True if mlx_cluster can be found on sys.path and MLX is usable, False otherwise.
    """
    try:
        if importlib.util.find_spec("mlx_cluster") is None:
            return False
    except (ValueError, ModuleNotFoundError):
        return False
    from molbakery.backends import is_mlx_usable

    return is_mlx_usable()


def _require_mlx_cluster():
    """
    Lazily import mlx_cluster helpers, raising an informative ImportError if missing.
    :return: tuple
        (fp_to_mlx, butina) symbols from mlx_cluster.
    """
    try:
        from mlx_cluster import butina, fp_to_mlx
    except ModuleNotFoundError as exc:
        if exc.name == "mlx_cluster":
            raise ImportError(
                "mlx-mol-cluster (mlx_cluster) is required for MLX GPU decoy diversity clustering. "
                'Install it with `pip install "molbakery[mlx]"` (or `pip install "molbakery[mlx-cuda13]"` '
                "on Linux CUDA 13), or pass diversity_cutoff=None to skip clustering."
            ) from exc
        raise
    return fp_to_mlx, butina


def _detect_torch_gpu_device(device: str | None = None) -> str | None:
    """
    Detect whether PyTorch is importable with an available GPU accelerator matching an optional
    device hint ('cuda', 'cuda:N', 'mps', 'mps:0', or None for auto CUDA -> MPS).
    :param device: str | None
        Optional normalized device hint.
    :return: str | None
        'torch-cuda', 'torch-mps', or None when PyTorch or the requested GPU is unavailable.
    """
    norm_dev = _normalize_device_hint(device)
    try:
        import torch

        if norm_dev is not None and (norm_dev == "cuda" or norm_dev.startswith("cuda:")):
            return "torch-cuda" if torch.cuda.is_available() else None
        if norm_dev is not None and (norm_dev == "mps" or norm_dev.startswith("mps:")):
            return "torch-mps" if (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()) else None
        if torch.cuda.is_available():
            return "torch-cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "torch-mps"
    except Exception:
        pass
    return None


def _resolve_butina_backend(
    gpu: bool,
    preferred_backend: str | None = None,
    device: str | None = None,
) -> str:
    """
    Resolve which Taylor-Butina clustering backend to execute.
    :param gpu: bool
        When False, always force the bounded-memory NumPy CPU path.
    :param preferred_backend: str | None
        Optional model backend hint ('mlx', 'torch', or None). When 'torch', prefers PyTorch
        CUDA/MPS tiled clustering over mlx-mol-cluster.
    :param device: str | None
        Optional device hint ('cpu', 'gpu', 'cuda', 'cuda:N', 'mps', 'mps:0', or None).
        Passing 'cpu' forces CPU execution even when gpu=True.
    :return: str
        One of 'mlx-mol-cluster', 'torch-cuda', 'torch-mps', or 'cpu'.
    """
    norm_dev = _normalize_device_hint(device)
    if not gpu or norm_dev == "cpu":
        return "cpu"
    if norm_dev is not None and (
        norm_dev == "cuda"
        or norm_dev.startswith("cuda:")
        or norm_dev == "mps"
        or norm_dev.startswith("mps:")
    ):
        torch_gpu = _detect_torch_gpu_device(norm_dev)
        return torch_gpu if torch_gpu is not None else "cpu"
    pref = preferred_backend.strip().lower() if isinstance(preferred_backend, str) else None
    if pref == "torch":
        torch_gpu = _detect_torch_gpu_device()
        return torch_gpu if torch_gpu is not None else "cpu"
    if _has_mlx_cluster():
        return "mlx-mol-cluster"
    torch_gpu = _detect_torch_gpu_device()
    if torch_gpu is not None:
        return torch_gpu
    return "cpu"


def _build_symmetric_csr(
    row_chunks: Sequence[np.ndarray],
    col_chunks: Sequence[np.ndarray],
    n: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build symmetric CSR adjacency arrays (indptr, indices) from strict lower-triangle hit chunks
    (r > c in row-major tile order) in vectorized NumPy with zero Python per-edge loops.
    Concatenating [r_all, c_all] places all < u neighbors before all > u neighbors for every u,
    so a stable argsort on src preserves strictly ascending neighbor order per node.
    :param row_chunks: Sequence[np.ndarray]
        Sequence of 1D integer arrays holding row indices (r > c) of matched lower-triangle edges.
    :param col_chunks: Sequence[np.ndarray]
        Sequence of 1D integer arrays holding column indices (c < r) of matched lower-triangle edges.
    :param n: int
        Total number of nodes in the graph.
    :return: tuple[np.ndarray, np.ndarray]
        (indptr, indices) where indptr has shape (n + 1,) dtype int64 and indices has dtype int32.
    """
    if not row_chunks:
        return np.zeros(n + 1, dtype=np.int64), np.empty(0, dtype=np.int32)

    r_all = np.concatenate(row_chunks)
    c_all = np.concatenate(col_chunks)
    if r_all.size == 0:
        return np.zeros(n + 1, dtype=np.int64), np.empty(0, dtype=np.int32)

    src = np.concatenate((r_all, c_all))
    dst = np.concatenate((c_all, r_all))
    del r_all, c_all

    counts = np.bincount(src, minlength=n)
    indptr = np.empty(n + 1, dtype=np.int64)
    indptr[0] = 0
    np.cumsum(counts, out=indptr[1:])
    del counts

    order = np.argsort(src, kind="stable")
    indices = dst[order].astype(np.int32, copy=False)
    return indptr, indices


def _butina_from_csr(
    indptr: np.ndarray,
    indices: np.ndarray,
    reordering: bool = False,
) -> list[tuple[int, ...]]:
    """
    Greedy Taylor-Butina clustering on symmetric CSR adjacency arrays (excluding self),
    matching mlx-mol-cluster and RDKit Butina.ClusterData tie-breaking and cluster member
    ordering bit-for-bit.

    For each node u, indices[indptr[u]:indptr[u + 1]] must contain all neighbors v != u
    in strictly ascending index order.
    :param indptr: np.ndarray
        CSR row pointer array of shape (n + 1,).
    :param indices: np.ndarray
        CSR column index array of neighbor node IDs in strictly ascending order per node.
    :param reordering: bool
        Whether to dynamically update unassigned neighbor counts after each cluster is formed.
    :return: list[tuple[int, ...]]
        Clusters sorted largest-first, each a tuple with centroid first and ascending members.
    """
    n = int(indptr.shape[0] - 1)
    if n == 0:
        return []
    seen = np.zeros(n, dtype=bool)
    deg = np.diff(indptr)
    clusters: list[tuple[int, ...]] = []

    if not reordering:
        # Sort by (degree, idx) descending — matches RDKit Butina.ClusterData's
        # sorted_indices = sorted([(len(nbrs), idx) ...], reverse=True).
        order = np.lexsort((-np.arange(n, dtype=np.int64), -deg)).tolist()
        for idx in order:
            if seen[idx]:
                continue
            seen[idx] = True
            start = int(indptr[idx])
            end = int(indptr[idx + 1])
            if start == end:
                clusters.append((idx,))
                continue
            nbrs = indices[start:end]
            unseen = nbrs[~seen[nbrs]]
            if unseen.size:
                seen[unseen] = True
                clusters.append((idx, *unseen.tolist()))
            else:
                clusters.append((idx,))
    else:
        # Lazy-update max-heap keyed by (-unassigned_degree, -idx) — O((N + E) log N)
        # instead of RDKit's O(N^2 log N) re-sort while preserving exact tie-breaking.
        deg_arr = deg.astype(np.int64, copy=True)
        nonzero_nodes = np.flatnonzero(deg_arr > 0)
        heap = [(-int(deg_arr[idx]), -int(idx)) for idx in nonzero_nodes.tolist()]
        heapq.heapify(heap)

        while heap:
            neg_d, neg_idx = heapq.heappop(heap)
            idx = -neg_idx
            if seen[idx] or -neg_d != int(deg_arr[idx]):
                continue

            seen[idx] = True
            start = int(indptr[idx])
            end = int(indptr[idx + 1])
            nbrs = indices[start:end]
            unseen = nbrs[~seen[nbrs]]
            if unseen.size:
                seen[unseen] = True
                cluster_list = [idx, *unseen.tolist()]
            else:
                cluster_list = [idx]
            clusters.append(tuple(cluster_list))

            # Decrement remaining unseen-neighbor counts for all unseen points touching this cluster.
            affected_chunks: list[np.ndarray] = []
            for member in cluster_list:
                ms = int(indptr[member])
                me = int(indptr[member + 1])
                if ms == me:
                    continue
                m_nbrs = indices[ms:me]
                m_unseen = m_nbrs[~seen[m_nbrs]]
                if m_unseen.size:
                    deg_arr[m_unseen] -= 1
                    affected_chunks.append(m_unseen)

            if affected_chunks:
                affected = (
                    affected_chunks[0]
                    if len(affected_chunks) == 1
                    else np.unique(np.concatenate(affected_chunks))
                )
                rem_deg = deg_arr[affected]
                keep = rem_deg > 0
                if np.any(keep):
                    for node_i, d_i in zip(affected[keep].tolist(), rem_deg[keep].tolist()):
                        heapq.heappush(heap, (-d_i, -node_i))

        # Remaining unseen points have 0 unseen neighbors; emit in descending idx order
        # to match RDKit Butina.ClusterData's final singleton pass.
        rem_nodes = np.flatnonzero(~seen)
        for idx in rem_nodes[::-1].tolist():
            clusters.append((idx,))

    clusters.sort(key=len, reverse=True)
    return clusters


def _cluster_butina_cpu(
    dense_fps: np.ndarray,
    distance_cutoff: float,
    reordering: bool = False,
    *,
    chunk_size: int = 5000,
) -> list[tuple[int, ...]]:
    """
    Bounded-memory CPU Taylor-Butina clustering via lower-triangle tiled NumPy matmuls and the
    shared vectorized CSR solver (matching mlx-mol-cluster's algorithm bit-for-bit so 100k+
    decoy pools never allocate an O(N^2) distance matrix).
    :param dense_fps: np.ndarray
        2D float32 binary fingerprint matrix of shape (N, B).
    :param distance_cutoff: float
        Maximum Tanimoto distance (1.0 - similarity) in [0.0, 1.0] to group two molecules into one cluster.
    :param reordering: bool
        Whether to enable dynamic unassigned-neighbor reordering.
    :param chunk_size: int
        Tile edge size controlling peak tile RAM (O(chunk_size^2)). Defaults to 5000.
    :return: list[tuple[int, ...]]
        Clusters ordered largest-first as tuples of candidate indices (centroid first).
    """
    if dense_fps.ndim != 2:
        raise ValueError(f"dense_fps must be a 2D array of shape (n_mols, n_bits), got shape {dense_fps.shape}")
    if isinstance(distance_cutoff, bool) or not isinstance(distance_cutoff, (int, float, np.floating, np.integer)):
        raise ValueError(f"distance_cutoff must be a float in [0.0, 1.0], got {distance_cutoff!r}")
    cutoff_f = float(distance_cutoff)
    if math.isnan(cutoff_f) or cutoff_f < 0.0 or cutoff_f > 1.0:
        raise ValueError(f"distance_cutoff must be in [0.0, 1.0], got {distance_cutoff}")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, (int, np.integer)) or chunk_size < 1:
        raise ValueError(f"chunk_size must be an integer >= 1, got {chunk_size!r}")
    chunk_sz = int(chunk_size)

    n = int(dense_fps.shape[0])
    if n == 0:
        return []
    if n == 1:
        return [(0,)]
    if cutoff_f == 1.0:
        # Every pair of binary fingerprints has Tanimoto distance <= 1.0.
        return [(n - 1, *range(n - 1))]

    fps = np.ascontiguousarray(dense_fps, dtype=np.float32)
    bits_set = np.sum(fps, axis=1, keepdims=True, dtype=np.float32)
    cutoff_f32 = np.float32(cutoff_f)
    one_f32 = np.float32(1.0)

    row_chunks: list[np.ndarray] = []
    col_chunks: list[np.ndarray] = []

    # Enumerate strict lower-triangle tiles: outer row block i, inner col block j <= i.
    # Matches mlx_cluster.butina's exact tile scan order so every node's < u neighbors
    # precede > u neighbors in strictly ascending order after stable argsort in _build_symmetric_csr.
    for i in range(0, n, chunk_sz):
        end_i = min(i + chunk_sz, n)
        bi = end_i - i
        fp_i = fps[i:end_i]
        bits_i = bits_set[i:end_i]
        for j in range(0, i + 1, chunk_sz):
            end_j = min(j + chunk_sz, n)
            bj = end_j - j
            fp_j = fp_i if j == i else fps[j:end_j]
            bits_j = bits_i if j == i else bits_set[j:end_j]

            intersections = fp_i @ fp_j.T
            union = bits_i + bits_j.T - intersections
            dist = one_f32 - intersections / np.maximum(union, one_f32)
            hit_mask = dist <= cutoff_f32
            if i == j:
                idx_b = np.arange(bi, dtype=np.int32)
                hit_mask &= idx_b[:, None] > idx_b[None, :]

            row_any = np.any(hit_mask, axis=1)
            active_r = np.flatnonzero(row_any)
            if active_r.size == 0:
                continue

            if active_r.size < bi * 0.5:
                flat = np.flatnonzero(hit_mask[active_r])
                r_sub, cols_l = np.divmod(flat, bj)
                rows_l = active_r[r_sub]
            else:
                flat = np.flatnonzero(hit_mask)
                rows_l, cols_l = np.divmod(flat, bj)

            row_chunks.append((rows_l + i).astype(np.int32, copy=False))
            col_chunks.append((cols_l + j).astype(np.int32, copy=False))

    if not row_chunks:
        return [(idx,) for idx in range(n - 1, -1, -1)]

    indptr, indices = _build_symmetric_csr(row_chunks, col_chunks, n)
    return _butina_from_csr(indptr, indices, reordering=bool(reordering))


def _cluster_decoys_butina(
    fps: Sequence[DataStructs.ExplicitBitVect] | np.ndarray,
    *,
    similarity_cutoff: float = 0.6,
    nbits: int = 2048,
    chunk_size: int = 5000,
    reordering: bool = False,
    gpu: bool = True,
    backend: str | None = None,
    device: str | None = None,
) -> list[tuple[int, ...]]:
    """
    Cluster candidate decoys with Taylor-Butina clustering via mlx-mol-cluster on MLX GPU (default
    when installed), the PyTorch CUDA/MPS port (molbakery.backends.torch._torch_butina) when PyTorch
    GPU clustering is active, or bounded-memory tiled NumPy CSR on CPU. Converts similarity_cutoff
    (e.g. 0.6 groups molecules with Tanimoto >= 0.6) into the distance threshold (1.0 - similarity_cutoff).
    :param fps: Sequence[DataStructs.ExplicitBitVect] | np.ndarray
        RDKit bit vectors, dense 0/1 array, or packed uint8 fingerprint matrix.
    :param similarity_cutoff: float
        Minimum Tanimoto similarity in [0.0, 1.0] for grouping two candidates into one cluster.
    :param nbits: int
        Bit length used when unpacking packed uint8 fingerprints.
    :param chunk_size: int
        Batch/tile size forwarded to mlx_cluster.butina, _torch_butina, or _cluster_butina_cpu.
    :param reordering: bool
        Whether to enable Taylor-Butina dynamic neighbor reordering.
    :param gpu: bool
        When True, use GPU acceleration (mlx-mol-cluster or PyTorch CUDA/MPS) when available,
        falling back cleanly to tiled CPU Taylor-Butina; when False, force tiled CPU Taylor-Butina.
    :param backend: str | None
        Optional model backend hint ('mlx', 'torch', or None) controlling GPU backend preference.
    :param device: str | None
        Optional device hint ('cpu', 'gpu', 'cuda', 'cuda:N', 'mps', 'mps:0', or None).
        Passing 'cpu' forces CPU execution; PyTorch GPU strings are forwarded to _torch_butina.
    :return: list[tuple[int, ...]]
        List of clusters, each a tuple of candidate indices ordered from largest cluster to smallest.
    """
    if (
        isinstance(similarity_cutoff, bool)
        or not isinstance(similarity_cutoff, (int, float))
        or not math.isfinite(similarity_cutoff)
        or not (0.0 <= similarity_cutoff <= 1.0)
    ):
        raise ValueError(f"similarity_cutoff must be a finite float in [0.0, 1.0], got {similarity_cutoff!r}")

    distance_cutoff = 1.0 - float(similarity_cutoff)
    packed_width = (nbits + 7) // 8
    resolved_backend = _resolve_butina_backend(gpu=gpu, preferred_backend=backend, device=device)

    if isinstance(fps, np.ndarray):
        if fps.ndim != 2:
            raise ValueError(
                f"fps must be a 2D array of shape (n_mols, n_bits) or (n_mols, ceil(n_bits / 8)), "
                f"got shape {fps.shape}"
            )
        n = fps.shape[0]
        if n == 0:
            return []
        if n == 1:
            return [(0,)]
        is_packed = fps.dtype == np.uint8 and fps.shape[1] == packed_width and nbits > packed_width
        dense = _unpack_fingerprints(fps, nbits=nbits, dtype=np.float32) if is_packed else fps.astype(np.float32, copy=False)
        mlx_input: Any = dense
    else:
        fp_list = list(fps)
        n = len(fp_list)
        if n == 0:
            return []
        if n == 1:
            return [(0,)]
        mlx_input = fp_list
        dense = None

    if resolved_backend == "mlx-mol-cluster":
        fp_to_mlx, butina = _require_mlx_cluster()
        return butina(fp_to_mlx(mlx_input), cutoff=distance_cutoff, chunk_size=chunk_size, reordering=reordering)

    if dense is None:
        dense = _unpack_fingerprints(_pack_fingerprints(mlx_input), nbits=mlx_input[0].GetNumBits(), dtype=np.float32)

    if resolved_backend in ("torch-cuda", "torch-mps"):
        # mlx-mol-cluster's GPU Taylor-Butina algorithm was ported to PyTorch
        # (molbakery.backends.torch._torch_butina) for PyTorch/CUDA/MPS users, sharing the
        # vectorized CSR solver with CPU fallback, and is only executed when PyTorch GPU
        # clustering is active.
        from molbakery.backends.torch import _torch_butina

        norm_dev = _normalize_device_hint(device)
        prefix = "cuda" if resolved_backend == "torch-cuda" else "mps"
        torch_dev = (
            norm_dev
            if (norm_dev is not None and (norm_dev == prefix or norm_dev.startswith(f"{prefix}:")))
            else prefix
        )
        return _torch_butina(
            dense,
            cutoff=distance_cutoff,
            chunk_size=chunk_size,
            reordering=reordering,
            device=torch_dev,
        )
    return _cluster_butina_cpu(dense, distance_cutoff, reordering=reordering, chunk_size=chunk_size)
