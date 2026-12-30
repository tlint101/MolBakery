"""Decoy pool structures, Arrow parquet caching, SMILES input parsing, and Tanimoto/scaffold screening."""

from __future__ import annotations

import json
import os
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from rdkit import Chem

from .properties import (
    ALL_DECOY_PROPS,
    BASE_MATCH_PROPS,
    SmilesInput,
    _compute_decoy_properties,
    _compute_morgan_fingerprints,
    _compute_murcko_scaffolds,
    _normalize_device_hint,
    _pack_fingerprints,
    _standardize_entries,
    _unpack_fingerprints,
    sascorer,
)

_POOL_META_KEY = b"molbakery_decoy_pool"
_LEGACY_POOL_META_KEY = b"mol_designer_decoy_pool"
_FP_BINARY_COL = "_fp_packed"
_POOL_FORMAT_VERSION = 1


@dataclass
class _DecoyPool:
    """
    Reusable base-CLM candidate pool holding 2D-standardized SMILES, Bemis-Murcko scaffolds,
    precomputed decoy descriptors, and packed uint8 Morgan fingerprints.
    """

    df: pd.DataFrame
    fps_packed: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if len(self.df) != self.fps_packed.shape[0]:
            raise ValueError(
                f"_DecoyPool row count mismatch: df has {len(self.df)} rows, "
                f"fps_packed has {self.fps_packed.shape[0]} rows."
            )
        if self.fps_packed.ndim != 2 or self.fps_packed.dtype != np.uint8:
            raise ValueError(
                f"fps_packed must be a 2D uint8 array, got shape={self.fps_packed.shape}, dtype={self.fps_packed.dtype}"
            )

    def __len__(self) -> int:
        return len(self.df)

    @property
    def smiles(self) -> list[str]:
        """Return canonical SMILES strings stored in the pool."""
        return self.df["smiles"].tolist()

    @property
    def fp_radius(self) -> int:
        """Return the Morgan fingerprint radius used to build this pool."""
        return int(self.metadata.get("fp_radius", 2))

    @property
    def fp_bits(self) -> int:
        """Return the Morgan fingerprint bit length used to build this pool."""
        return int(self.metadata.get("fp_bits", 2048))

    @property
    def has_sa(self) -> bool:
        """Return True if SA_Score is precomputed in the pool DataFrame."""
        return "SA_Score" in self.df.columns

    @classmethod
    def concat(cls, pools: Sequence["_DecoyPool"]) -> "_DecoyPool":
        """
        Merge multiple compatible DecoyPools, deduplicating by canonical SMILES.
        :param pools: Sequence[_DecoyPool]
            Pools with matching fingerprint settings, standardization mode, and columns.
        :return: _DecoyPool
            Combined deduplicated _DecoyPool.
        """
        pool_list = [p for p in pools if len(p) > 0]
        if not pool_list:
            if not pools:
                raise ValueError("Cannot concatenate an empty sequence of pools.")
            return pools[0]

        ref = pool_list[0]
        for other in pool_list[1:]:
            if other.fp_radius != ref.fp_radius or other.fp_bits != ref.fp_bits:
                raise ValueError(
                    f"Incompatible fingerprint settings: ({ref.fp_radius}, {ref.fp_bits}) vs "
                    f"({other.fp_radius}, {other.fp_bits})."
                )
            if bool(other.metadata.get("uncharge", True)) != bool(ref.metadata.get("uncharge", True)):
                raise ValueError("Incompatible standardization setting (`uncharge`) across pools.")
            if list(other.df.columns) != list(ref.df.columns):
                raise ValueError(
                    f"Incompatible pool columns: {list(ref.df.columns)} vs {list(other.df.columns)}."
                )

        combined_df = pd.concat([p.df for p in pool_list], ignore_index=True)
        combined_fps = np.vstack([p.fps_packed for p in pool_list])
        keep_mask = ~combined_df["smiles"].duplicated(keep="first").to_numpy()
        dedup_df = combined_df.loc[keep_mask].reset_index(drop=True)
        dedup_fps = np.ascontiguousarray(combined_fps[keep_mask])

        merged_meta = dict(ref.metadata)
        merged_meta["n_mols"] = len(dedup_df)
        return cls(df=dedup_df, fps_packed=dedup_fps, metadata=merged_meta)


def _build_decoy_pool_from_mols(
    smiles: Sequence[str],
    mols: Sequence[Chem.Mol],
    *,
    fp_radius: int = 2,
    fp_bits: int = 2048,
    include_sa: bool = True,
    uncharge: bool = True,
    temp: float | None = None,
    num_threads: int = 0,
) -> _DecoyPool:
    """
    Build a _DecoyPool from pre-parsed, already-standardized (smiles, mol) pairs by computing
    descriptors, Bemis-Murcko scaffolds, and packed uint8 Morgan fingerprints.
    :param smiles: Sequence[str]
        Standardized canonical SMILES strings aligned with mols.
    :param mols: Sequence[Chem.Mol]
        Standardized RDKit Mol objects aligned with smiles.
    :param fp_radius: int
        Morgan fingerprint radius (2 = ECFP4, 3 = ECFP6).
    :param fp_bits: int
        Morgan fingerprint length in bits.
    :param include_sa: bool
        Whether to compute and store SA_Score alongside the other descriptors.
    :param uncharge: bool
        Standardization uncharge setting recorded in pool metadata.
    :param temp: float | None
        Optional sampling temperature recorded in pool metadata.
    :param num_threads: int
        Thread count for descriptor and fingerprint generation (0 = all hardware threads).
    :return: _DecoyPool
        Populated _DecoyPool ready for caching or decoy selection.
    """
    smi_list = list(smiles)
    mol_list = list(mols)
    if len(smi_list) != len(mol_list):
        raise ValueError(f"smiles ({len(smi_list)}) and mols ({len(mol_list)}) must have equal length.")

    prop_cols = ALL_DECOY_PROPS if include_sa else (*BASE_MATCH_PROPS, "TPSA", "RingCount")
    nbytes = (fp_bits + 7) // 8

    if not smi_list:
        empty_df = pd.DataFrame(columns=["smiles", "scaffold", *prop_cols])
        empty_fps = np.empty((0, nbytes), dtype=np.uint8)
        meta = {
            "format_version": _POOL_FORMAT_VERSION,
            "fp_radius": int(fp_radius),
            "fp_bits": int(fp_bits),
            "include_sa": bool(include_sa),
            "uncharge": bool(uncharge),
            "temp": temp,
            "n_mols": 0,
        }
        return _DecoyPool(df=empty_df, fps_packed=empty_fps, metadata=meta)

    props_df = _compute_decoy_properties(mol_list, columns=prop_cols, num_threads=num_threads)
    scaffolds = _compute_murcko_scaffolds(mol_list)
    fp_threads = None if num_threads <= 0 else num_threads
    fps = _compute_morgan_fingerprints(mol_list, radius=fp_radius, nbits=fp_bits, num_threads=fp_threads)
    fps_packed = _pack_fingerprints(fps)

    pool_df = pd.DataFrame({"smiles": smi_list, "scaffold": scaffolds})
    for col in prop_cols:
        pool_df[col] = props_df[col].to_numpy()

    meta = {
        "format_version": _POOL_FORMAT_VERSION,
        "fp_radius": int(fp_radius),
        "fp_bits": int(fp_bits),
        "include_sa": bool(include_sa),
        "uncharge": bool(uncharge),
        "temp": temp,
        "n_mols": len(pool_df),
    }
    return _DecoyPool(df=pool_df, fps_packed=fps_packed, metadata=meta)


def _require_pyarrow():
    """
    Lazily import pyarrow and pyarrow.parquet, raising an informative ImportError if missing.
    :return: tuple
        (pyarrow, pyarrow.parquet) modules.
    """
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ModuleNotFoundError as exc:
        raise ImportError(
            "pyarrow is required to save/load .parquet decoy pools. Install it with `pip install pyarrow`."
        ) from exc
    return pa, pq


def _save_decoy_pool(pool: _DecoyPool, path: str | Path) -> Path:
    """
    Atomically persist a _DecoyPool (DataFrame, packed uint8 fingerprints, and JSON metadata) into
    one self-contained .parquet file via a temporary .partial file and os.replace().
    :param pool: _DecoyPool
        Pool object to save.
    :param path: str | Path
        Destination file path (.parquet suffix added if omitted).
    :return: Path
        Final saved .parquet path.
    """
    pa, pq = _require_pyarrow()
    dest = Path(path)
    if dest.suffix.lower() != ".parquet":
        dest = dest.with_name(dest.name + ".parquet")
    dest.parent.mkdir(parents=True, exist_ok=True)

    df_out = pool.df.copy()
    if len(pool) > 0:
        nbytes = int(pool.fps_packed.shape[1])
        fps_contig = np.ascontiguousarray(pool.fps_packed, dtype=np.uint8)
        fp_array = pa.Array.from_buffers(
            pa.binary(nbytes),
            len(pool),
            [None, pa.py_buffer(fps_contig.ravel())],
        )
    else:
        nbytes = (pool.fp_bits + 7) // 8
        fp_array = pa.array([], type=pa.binary(nbytes))

    table = pa.Table.from_pandas(df_out, preserve_index=False)
    table = table.append_column(_FP_BINARY_COL, fp_array)

    meta = dict(pool.metadata)
    meta.setdefault("format_version", _POOL_FORMAT_VERSION)
    meta["fp_radius"] = pool.fp_radius
    meta["fp_bits"] = pool.fp_bits
    meta["include_sa"] = pool.has_sa
    meta["n_mols"] = len(pool)

    existing_meta = dict(table.schema.metadata or {})
    existing_meta[_POOL_META_KEY] = json.dumps(meta).encode("utf-8")
    table = table.replace_schema_metadata(existing_meta)

    partial = dest.with_name(dest.name + ".partial")
    try:
        pq.write_table(table, str(partial), compression="zstd")
        os.replace(partial, dest)
    except BaseException:
        if partial.exists():
            partial.unlink()
        raise
    return dest


def _load_decoy_pool(path: str | Path) -> _DecoyPool:
    """
    Load a _DecoyPool saved by _save_decoy_pool() from a single .parquet file.
    :param path: str | Path
        Path to an existing decoy pool .parquet file.
    :return: _DecoyPool
        Restored _DecoyPool with DataFrame, packed uint8 fingerprints, and metadata.
    """
    pa, pq = _require_pyarrow()
    src = Path(path)
    if not src.is_file():
        raise FileNotFoundError(f"Decoy pool file not found: {src}")

    table = pq.read_table(str(src))
    meta_map = table.schema.metadata or {}
    # Accept legacy mol_designer pools so pre-rename .parquet caches keep loading.
    raw_meta = meta_map.get(_POOL_META_KEY) or meta_map.get(_LEGACY_POOL_META_KEY)
    if raw_meta is None:
        raise ValueError(
            f"{src} is not a molbakery decoy pool .parquet file (missing {_POOL_META_KEY.decode()} metadata)."
        )
    metadata = json.loads(raw_meta.decode("utf-8"))
    if _FP_BINARY_COL not in table.column_names:
        raise ValueError(f"{src} is missing packed fingerprint column {_FP_BINARY_COL!r}.")

    fp_bits = int(metadata.get("fp_bits", 2048))
    if fp_bits < 1:
        raise ValueError(f"{src} has invalid fp_bits={fp_bits!r} in metadata.")
    nbytes = (fp_bits + 7) // 8
    fp_col = table.column(_FP_BINARY_COL)
    if fp_col.null_count > 0:
        raise ValueError(
            f"{src} contains {fp_col.null_count} null fingerprint entry/entries in column {_FP_BINARY_COL!r}."
        )
    n_rows = len(fp_col)
    if n_rows == 0:
        fps_packed = np.empty((0, nbytes), dtype=np.uint8)
    elif pa.types.is_fixed_size_binary(fp_col.type):
        if fp_col.type.byte_width != nbytes:
            raise ValueError(
                f"{src} contains wrong-length fixed-size binary column {_FP_BINARY_COL!r}: "
                f"expected {nbytes} bytes (fp_bits={fp_bits}), got {fp_col.type.byte_width} bytes."
            )
        combined = fp_col.combine_chunks()
        data_buf = combined.buffers()[1]
        expected_bytes = n_rows * nbytes
        byte_offset = combined.offset * nbytes
        if data_buf is None or len(data_buf) < byte_offset + expected_bytes:
            raise ValueError(
                f"{src} has truncated fingerprint buffer in column {_FP_BINARY_COL!r}: "
                f"expected at least {byte_offset + expected_bytes} bytes, "
                f"got {0 if data_buf is None else len(data_buf)}."
            )
        fps_packed = (
            np.frombuffer(data_buf, dtype=np.uint8, count=expected_bytes, offset=byte_offset)
            .reshape(n_rows, nbytes)
            .copy()
        )
    else:
        fp_list = fp_col.to_pylist()
        for row_idx, item in enumerate(fp_list):
            if not isinstance(item, (bytes, bytearray, memoryview)):
                raise ValueError(
                    f"{src} contains invalid fingerprint entry at row {row_idx} in column "
                    f"{_FP_BINARY_COL!r}: expected {nbytes}-byte binary value, got {type(item).__name__}."
                )
            if len(item) != nbytes:
                raise ValueError(
                    f"{src} contains wrong-length fingerprint entry at row {row_idx} in column "
                    f"{_FP_BINARY_COL!r}: expected {nbytes} bytes (fp_bits={fp_bits}), got {len(item)} bytes."
                )
        fps_packed = np.frombuffer(b"".join(fp_list), dtype=np.uint8).reshape(n_rows, nbytes).copy()

    df = table.drop([_FP_BINARY_COL]).to_pandas()
    return _DecoyPool(df=df, fps_packed=fps_packed, metadata=metadata)

_FILE_SUFFIXES = {".csv", ".tsv", ".smi", ".smiles", ".txt"}


def _resolve_smiles_column(df: pd.DataFrame, smiles_col: str) -> str:
    """
    Resolve the SMILES column name in a DataFrame, with a case-insensitive fallback for 'smiles'.
    :param df: pd.DataFrame
        Input table to inspect.
    :param smiles_col: str
        Requested SMILES column name.
    :return: str
        Matched column name present in df.
    """
    if smiles_col in df.columns:
        return smiles_col
    if smiles_col == "smiles":
        for col in df.columns:
            if isinstance(col, str) and col.lower() == "smiles":
                return col
    raise ValueError(f"Column {smiles_col!r} not found in table; available columns: {list(df.columns)}")


def _read_smiles_file(path: Path, smiles_col: str) -> list[Any]:
    """
    Read raw SMILES entries from a .csv, .tsv, .smi, .smiles, or .txt file.
    :param path: Path
        Path to the input file.
    :param smiles_col: str
        Column name to read when path is a .csv or .tsv file.
    :return: list[Any]
        Extracted raw SMILES values.
    """
    if not path.is_file():
        raise FileNotFoundError(f"SMILES input file not found: {path}")
    suffix = path.suffix.lower()
    if suffix in (".csv", ".tsv"):
        sep = "\t" if suffix == ".tsv" else ","
        df = pd.read_csv(path, sep=sep)
        col = _resolve_smiles_column(df, smiles_col)
        return df[col].tolist()

    raw: list[str] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            token = stripped.split()[0]
            if not raw and token.lower() in ("smiles", "smi", "canonical_smiles"):
                continue
            raw.append(token)
    return raw


def _extract_raw_smiles(
    source: SmilesInput | Chem.Mol,
    *,
    smiles_col: str = "smiles",
    param_name: str = "actives",
) -> list[str | Chem.Mol]:
    """
    Extract raw SMILES or RDKit Mol entries from a list, set, Series, DataFrame, or file path.
    :param source: str | Path | Sequence[str] | set[str] | pd.Series | pd.DataFrame | Chem.Mol
        Input SMILES container or file path (.csv, .tsv, .smi, .smiles, .txt).
    :param smiles_col: str
        Column name to read when source is a DataFrame or CSV/TSV file.
    :param param_name: str
        Parameter name shown in validation error messages.
    :return: list[str | Chem.Mol]
        Raw list of extracted entries before 2D standardization.
    """
    if source is None:
        raise ValueError(f"{param_name} cannot be None.")
    if isinstance(source, Path):
        return _read_smiles_file(source, smiles_col)
    if isinstance(source, str):
        p = Path(source)
        try:
            is_existing = p.is_file()
        except OSError:
            is_existing = False
        if is_existing:
            return _read_smiles_file(p, smiles_col)
        if len(p.name) <= 255 and p.suffix.lower() in _FILE_SUFFIXES:
            raise FileNotFoundError(f"SMILES input file not found: {p}")
        return [source]
    if isinstance(source, pd.DataFrame):
        col = _resolve_smiles_column(source, smiles_col)
        return source[col].tolist()
    if isinstance(source, pd.Series):
        return source.tolist()
    if isinstance(source, Chem.Mol):
        return [source]
    try:
        return list(source)
    except TypeError as exc:
        raise TypeError(
            f"{param_name} must be a list/Series/DataFrame of SMILES or a file path, got {type(source).__name__}."
        ) from exc


@dataclass
class _PreparedActives:
    """Standardized, deduplicated active set with descriptors, scaffolds, and ECFP/FCFP4 fingerprints."""

    df: pd.DataFrame
    mols: list[Chem.Mol]
    fps_packed: np.ndarray
    fcfp4_packed: np.ndarray
    fp_radius: int
    fp_bits: int
    uncharge: bool
    n_raw: int
    n_invalid: int
    n_duplicates: int

    def __len__(self) -> int:
        return len(self.df)


def _load_actives(
    actives: SmilesInput,
    *,
    smiles_col: str = "smiles",
    fp_radius: int = 2,
    fp_bits: int = 2048,
    include_sa: bool = True,
    uncharge: bool = True,
    num_threads: int = 0,
) -> _PreparedActives:
    """
    Parse, 2D-standardize, deduplicate (preserving original query_idx), and featurize an
    actives-only input dataset for decoy generation.
    :param actives: str | Path | Sequence[str] | set[str] | pd.Series | pd.DataFrame
        Active molecules as list/tuple/set of SMILES, pd.Series, pd.DataFrame, or file path.
    :param smiles_col: str
        Column name to read when actives is a DataFrame or CSV/TSV file.
    :param fp_radius: int
        Morgan fingerprint radius for active-vs-decoy exclusion (2 = ECFP4, 3 = ECFP6).
    :param fp_bits: int
        Morgan fingerprint bit length.
    :param include_sa: bool
        Whether to compute SA_Score for the active molecules.
    :param uncharge: bool
        Whether to neutralize ionizable functional groups during 2D standardization.
    :param num_threads: int
        Thread count for descriptor and fingerprint generation (0 = all hardware threads).
    :return: _PreparedActives
        Standardized active DataFrame, RDKit Mol list, and packed ECFP/FCFP4 fingerprints.
    """
    raw_entries = _extract_raw_smiles(actives, smiles_col=smiles_col, param_name="actives")
    if not raw_entries:
        raise ValueError("actives is empty; provide at least one valid active SMILES.")

    query_indices, std_smiles, std_mols, n_invalid, n_duplicates = _standardize_entries(
        raw_entries, uncharge=uncharge, deduplicate=True
    )

    if n_invalid > 0:
        warnings.warn(
            f"Dropped {n_invalid} invalid or dummy-containing active entry/entries out of {len(raw_entries)}.",
            UserWarning,
            stacklevel=2,
        )
    if n_duplicates > 0:
        warnings.warn(
            f"Deduplicated {n_duplicates} duplicate active SMILES after 2D standardization (keeping first query_idx).",
            UserWarning,
            stacklevel=2,
        )
    if not std_smiles:
        raise ValueError("No valid active molecules remained after 2D standardization.")

    want_sa = bool(include_sa and sascorer is not None)
    prop_cols = ALL_DECOY_PROPS if want_sa else (*BASE_MATCH_PROPS, "TPSA", "RingCount")
    props_df = _compute_decoy_properties(std_mols, columns=prop_cols, num_threads=num_threads)
    scaffolds = _compute_murcko_scaffolds(std_mols)

    fp_threads = None if num_threads <= 0 else num_threads
    ecfp = _compute_morgan_fingerprints(std_mols, radius=fp_radius, nbits=fp_bits, use_features=False, num_threads=fp_threads)
    fcfp4 = _compute_morgan_fingerprints(std_mols, radius=2, nbits=2048, use_features=True, num_threads=fp_threads)

    active_df = pd.DataFrame(
        {
            "query_idx": np.asarray(query_indices, dtype=np.int64),
            "smiles": std_smiles,
            "scaffold": scaffolds,
        }
    )
    for col in prop_cols:
        active_df[col] = props_df[col].to_numpy()

    return _PreparedActives(
        df=active_df,
        mols=std_mols,
        fps_packed=_pack_fingerprints(ecfp),
        fcfp4_packed=_pack_fingerprints(fcfp4),
        fp_radius=int(fp_radius),
        fp_bits=int(fp_bits),
        uncharge=bool(uncharge),
        n_raw=len(raw_entries),
        n_invalid=n_invalid,
        n_duplicates=n_duplicates,
    )


def _parse_exclude_smiles(
    exclude_smiles: SmilesInput | None,
    *,
    smiles_col: str = "smiles",
    uncharge: bool = True,
) -> set[str]:
    """
    Parse and 2D-standardize optional exclusion SMILES (e.g. weak binders or training molecules).
    :param exclude_smiles: str | Path | Sequence[str] | set[str] | pd.Series | pd.DataFrame | None
        Optional SMILES sequence, set, Series, DataFrame, or file path to exclude.
    :param smiles_col: str
        Column name to read when exclude_smiles is a DataFrame or CSV/TSV file.
    :param uncharge: bool
        Whether to neutralize ionizable groups to match active and pool standardization.
    :return: set[str]
        Set of standardized canonical SMILES strings to exclude.
    """
    if exclude_smiles is None:
        return set()
    raw = _extract_raw_smiles(exclude_smiles, smiles_col=smiles_col, param_name="exclude_smiles")
    _, std_smiles, _, _, _ = _standardize_entries(raw, uncharge=uncharge, deduplicate=True)
    return set(std_smiles)


def _unpack_packed_mlx(
    packed: np.ndarray,
    *,
    mx_mod: Any,
    shifts: Any,
    one: Any,
    nbits: int,
    dtype: Any,
) -> Any:
    """Unpack little-endian uint8 fingerprint rows directly on MLX GPU to target dtype."""
    arr = mx_mod.array(np.ascontiguousarray(packed, dtype=np.uint8))
    bits = ((arr[:, :, None] >> shifts[None, None, :]) & one).reshape(arr.shape[0], -1)
    if bits.shape[1] != nbits:
        bits = bits[:, :nbits]
    return bits.astype(dtype)


def _compute_max_tanimoto_against_reference(
    query_fps_packed: np.ndarray,
    ref_fps_packed: np.ndarray,
    *,
    nbits: int = 2048,
    chunk_size: int = 10_000,
    gpu: bool = True,
    backend: str | None = None,
    device: str | None = None,
) -> np.ndarray:
    """
    Compute each query fingerprint's exact maximum (nearest-neighbor) Tanimoto similarity against
    all reference fingerprints using chunked matrix multiplication on MLX GPU (GPU uint8 bit-unpack
    + exact float16 GEMM when nbits <= 2048, float32 otherwise) or PyTorch CUDA/MPS GPU when
    available, falling back cleanly to identical chunked NumPy matmul on CPU-only hosts.
    :param query_fps_packed: np.ndarray
        Packed uint8 query fingerprint matrix of shape (N, ceil(nbits / 8)).
    :param ref_fps_packed: np.ndarray
        Packed uint8 reference fingerprint matrix of shape (M, ceil(nbits / 8)).
    :param nbits: int
        Fingerprint length in bits.
    :param chunk_size: int
        Number of query rows evaluated per matrix multiplication chunk.
    :param gpu: bool
        When True, attempt MLX GPU then PyTorch GPU (CUDA/MPS) execution before falling back to NumPy.
    :param backend: str | None
        Optional model backend hint ('mlx', 'torch', or None). When 'torch', skips MLX and uses
        PyTorch CUDA/MPS GPU directly when available.
    :param device: str | None
        Optional device hint ('cpu', 'gpu', 'cuda', 'cuda:N', 'mps', 'mps:0', or None).
        Passing 'cpu' forces NumPy CPU execution; PyTorch GPU strings target that exact device.
    :return: np.ndarray
        Float32 array of shape (N,) containing max_j Tanimoto(query_i, ref_j).
    """
    if query_fps_packed.ndim != 2 or ref_fps_packed.ndim != 2:
        raise ValueError(
            f"query_fps_packed and ref_fps_packed must be 2D uint8 arrays, got shapes "
            f"{query_fps_packed.shape} and {ref_fps_packed.shape}"
        )
    n_query = int(query_fps_packed.shape[0])
    n_ref = int(ref_fps_packed.shape[0])
    if n_query == 0:
        return np.empty(0, dtype=np.float32)
    if n_ref == 0:
        return np.zeros(n_query, dtype=np.float32)

    out = np.empty(n_query, dtype=np.float32)

    pref = backend.strip().lower() if isinstance(backend, str) else None
    norm_dev = _normalize_device_hint(device)
    use_gpu = bool(gpu) and (norm_dev != "cpu")
    explicit_torch_gpu = norm_dev is not None and (
        norm_dev == "cuda"
        or norm_dev.startswith("cuda:")
        or norm_dev == "mps"
        or norm_dev.startswith("mps:")
    )

    mx = None
    mlx_shifts = None
    mlx_one = None
    mlx_matmul_dtype = None
    ref_mx = None
    ref_counts_mx = None
    ref_dense = None
    ref_counts = None
    torch_mod = None
    torch_device = None
    ref_t = None
    ref_counts_t = None
    zero_t = None
    if use_gpu:
        if pref != "torch" and not explicit_torch_gpu:
            from molbakery.backends import try_import_mlx_core

            _mx = try_import_mlx_core()
            if _mx is not None:
                try:
                    # Binary dot products over <= 2048 bits are exact integers in [0, 2048],
                    # which fit losslessly in IEEE-754 float16's 11-bit significand.
                    _shifts = _mx.arange(8, dtype=_mx.uint8)
                    _one = _mx.array(1, dtype=_mx.uint8)
                    _mm_dtype = _mx.float16 if nbits <= 2048 else _mx.float32
                    ref_bits = _unpack_packed_mlx(
                        ref_fps_packed,
                        mx_mod=_mx,
                        shifts=_shifts,
                        one=_one,
                        nbits=nbits,
                        dtype=_mm_dtype,
                    )
                    ref_mx = ref_bits.T                                      # (B, M)
                    ref_counts_mx = _mx.sum(ref_bits.astype(_mx.float32), axis=1)  # (M,)
                    _mx.eval(ref_mx, ref_counts_mx, _shifts, _one)
                    mx = _mx
                    mlx_shifts = _shifts
                    mlx_one = _one
                    mlx_matmul_dtype = _mm_dtype
                except Exception:
                    mx = None

        if mx is None:
            ref_dense = _unpack_fingerprints(ref_fps_packed, nbits=nbits, dtype=np.float32)
            ref_counts = ref_dense.sum(axis=1)  # (M,)
            try:
                import torch as _torch

                _dev = None
                if norm_dev is not None and (norm_dev == "cuda" or norm_dev.startswith("cuda:")):
                    if _torch.cuda.is_available():
                        _dev = _torch.device(norm_dev)
                elif norm_dev is not None and (norm_dev == "mps" or norm_dev.startswith("mps:")):
                    if hasattr(_torch.backends, "mps") and _torch.backends.mps.is_available():
                        _dev = _torch.device(norm_dev)
                elif _torch.cuda.is_available():
                    _dev = _torch.device("cuda")
                elif hasattr(_torch.backends, "mps") and _torch.backends.mps.is_available():
                    _dev = _torch.device("mps")

                if _dev is not None:
                    with _torch.inference_mode():
                        ref_t = _torch.as_tensor(
                            np.ascontiguousarray(ref_dense.T), dtype=_torch.float32, device=_dev
                        )  # (B, M)
                        ref_counts_t = _torch.as_tensor(ref_counts, dtype=_torch.float32, device=_dev)  # (M,)
                        zero_t = _torch.tensor(0.0, dtype=_torch.float32, device=_dev)
                    torch_mod = _torch
                    torch_device = _dev
            except Exception:
                torch_mod = None
                torch_device = None
                ref_t = None
                ref_counts_t = None
                zero_t = None
    else:
        ref_dense = _unpack_fingerprints(ref_fps_packed, nbits=nbits, dtype=np.float32)
        ref_counts = ref_dense.sum(axis=1)  # (M,)

    for start in range(0, n_query, chunk_size):
        end = min(start + chunk_size, n_query)
        if mx is not None:
            q_mx = _unpack_packed_mlx(
                query_fps_packed[start:end],
                mx_mod=mx,
                shifts=mlx_shifts,
                one=mlx_one,
                nbits=nbits,
                dtype=mlx_matmul_dtype,
            )
            q_counts = mx.sum(q_mx.astype(mx.float32), axis=1, keepdims=True)  # (C, 1)
            inter = (q_mx @ ref_mx).astype(mx.float32)                         # (C, M)
            denom = q_counts + ref_counts_mx[None, :] - inter
            sim = mx.where(denom > 0, inter / mx.maximum(denom, 1.0), 0.0)
            max_sim = mx.max(sim, axis=1)
            mx.eval(max_sim)
            out[start:end] = np.asarray(max_sim, dtype=np.float32)
        elif torch_mod is not None:
            q_dense = _unpack_fingerprints(query_fps_packed[start:end], nbits=nbits, dtype=np.float32)
            with torch_mod.inference_mode():
                q_t = torch_mod.as_tensor(q_dense, dtype=torch_mod.float32, device=torch_device)
                q_counts = q_t.sum(dim=1, keepdim=True)  # (C, 1)
                inter = q_t @ ref_t                      # (C, M)
                denom = q_counts + ref_counts_t.unsqueeze(0) - inter
                sim = torch_mod.where(denom > 0.0, inter / torch_mod.clamp(denom, min=1.0), zero_t)
                max_sim = sim.max(dim=1).values
                out[start:end] = max_sim.cpu().numpy().astype(np.float32, copy=False)
        else:
            q_dense = _unpack_fingerprints(query_fps_packed[start:end], nbits=nbits, dtype=np.float32)
            q_counts = q_dense.sum(axis=1, keepdims=True)   # (C, 1)
            inter = q_dense @ ref_dense.T                   # (C, M)
            denom = q_counts + ref_counts[None, :] - inter
            sim = np.where(denom > 0.0, inter / np.maximum(denom, 1.0), 0.0)
            out[start:end] = sim.max(axis=1).astype(np.float32, copy=False)

    return out


def _ensure_pool_features(
    pool: _DecoyPool,
    *,
    needed_props: Sequence[str],
    fp_radius: int,
    fp_bits: int,
    uncharge: bool,
    num_threads: int = 0,
) -> _DecoyPool:
    """
    Ensure a cached or user-provided _DecoyPool contains all requested descriptors, scaffolds, and
    matching fingerprint settings, computing any missing features on the fly.
    :param pool: _DecoyPool
        Candidate pool to inspect and complete if needed.
    :param needed_props: Sequence[str]
        Descriptor columns required downstream.
    :param fp_radius: int
        Target Morgan fingerprint radius.
    :param fp_bits: int
        Target Morgan fingerprint length in bits.
    :param uncharge: bool
        Expected 2D standardization uncharge setting (warns on mismatch).
    :param num_threads: int
        Thread count for any on-the-fly descriptor or fingerprint computation.
    :return: _DecoyPool
        Original pool if complete, or an updated _DecoyPool with missing features populated.
    """
    pool_uncharge = pool.metadata.get("uncharge")
    if pool_uncharge is not None and bool(pool_uncharge) != bool(uncharge):
        warnings.warn(
            f"_DecoyPool was built with uncharge={bool(pool_uncharge)}, while uncharge={bool(uncharge)} "
            f"was requested. Pass matching uncharge={bool(pool_uncharge)} for consistent 2D standardization.",
            UserWarning,
            stacklevel=2,
        )

    missing_props = [p for p in needed_props if p not in pool.df.columns]
    need_scaffold = "scaffold" not in pool.df.columns
    need_fp = (pool.fp_radius != fp_radius) or (pool.fp_bits != fp_bits)

    if not missing_props and not need_scaffold and not need_fp:
        return pool

    if len(pool) == 0:
        df_new = pool.df.copy()
        for col in missing_props:
            df_new[col] = pd.Series(dtype=np.float64)
        if need_scaffold:
            df_new["scaffold"] = pd.Series(dtype=object)
        ordered_cols = [
            "smiles",
            "scaffold",
            *[c for c in ALL_DECOY_PROPS if c in df_new.columns],
            *[c for c in df_new.columns if c not in {"smiles", "scaffold", *ALL_DECOY_PROPS}],
        ]
        df_new = df_new[ordered_cols]
        meta = dict(pool.metadata)
        fps_new = pool.fps_packed
        if need_fp:
            fps_new = np.empty((0, (fp_bits + 7) // 8), dtype=np.uint8)
            meta["fp_radius"] = int(fp_radius)
            meta["fp_bits"] = int(fp_bits)
        meta["include_sa"] = "SA_Score" in df_new.columns
        meta["n_mols"] = 0
        return _DecoyPool(df=df_new, fps_packed=fps_new, metadata=meta)

    mols = [Chem.MolFromSmiles(s) if isinstance(s, str) and s.strip() else None for s in pool.df["smiles"]]
    valid_mask = [m is not None for m in mols]
    if not all(valid_mask):
        keep_idx = [i for i, ok in enumerate(valid_mask) if ok]
        mols = [mols[i] for i in keep_idx]
        df_new = pool.df.iloc[keep_idx].reset_index(drop=True).copy()
        fps_new = np.ascontiguousarray(pool.fps_packed[keep_idx])
    else:
        df_new = pool.df.copy()
        fps_new = pool.fps_packed

    if missing_props and mols:
        extra = _compute_decoy_properties(mols, columns=missing_props, num_threads=num_threads)
        for col in missing_props:
            df_new[col] = extra[col].to_numpy()

    if need_scaffold:
        df_new["scaffold"] = _compute_murcko_scaffolds(mols) if mols else []

    meta = dict(pool.metadata)
    if need_fp:
        fp_threads = None if num_threads <= 0 else num_threads
        fps = _compute_morgan_fingerprints(mols, radius=fp_radius, nbits=fp_bits, num_threads=fp_threads)
        fps_new = _pack_fingerprints(fps) if fps else np.empty((0, (fp_bits + 7) // 8), dtype=np.uint8)
        meta["fp_radius"] = int(fp_radius)
        meta["fp_bits"] = int(fp_bits)

    ordered_cols = [
        "smiles",
        "scaffold",
        *[c for c in ALL_DECOY_PROPS if c in df_new.columns],
        *[c for c in df_new.columns if c not in {"smiles", "scaffold", *ALL_DECOY_PROPS}],
    ]
    df_new = df_new[ordered_cols]

    meta["include_sa"] = "SA_Score" in df_new.columns
    meta["n_mols"] = len(df_new)
    return _DecoyPool(df=df_new, fps_packed=fps_new, metadata=meta)


def _normalize_pool_source(
    pool: _DecoyPool | SmilesInput,
    *,
    smiles_col: str,
    fp_radius: int,
    fp_bits: int,
    include_sa: bool,
    uncharge: bool,
    num_threads: int = 0,
) -> _DecoyPool:
    """
    Load or build a _DecoyPool from a _DecoyPool object, .parquet cache path, SMILES file, DataFrame,
    Series, or sequence of SMILES strings.
    :param pool: _DecoyPool | str | Path | Sequence[str] | set[str] | pd.Series | pd.DataFrame
        Candidate pool source.
    :param smiles_col: str
        Column name to read when pool is a DataFrame or CSV/TSV file.
    :param fp_radius: int
        Morgan fingerprint radius used when building a pool from SMILES.
    :param fp_bits: int
        Morgan fingerprint length in bits.
    :param include_sa: bool
        Whether to compute SA_Score when building a pool from SMILES.
    :param uncharge: bool
        Whether to neutralize ionizable functional groups during 2D standardization.
    :param num_threads: int
        Thread count for descriptor and fingerprint generation.
    :return: _DecoyPool
        Standardized _DecoyPool ready for similarity filtering.
    """
    if isinstance(pool, _DecoyPool):
        return pool

    if isinstance(pool, Path):
        if pool.suffix.lower() == ".parquet":
            return _load_decoy_pool(pool)
        raw = _read_smiles_file(pool, smiles_col)
    elif isinstance(pool, str):
        p = Path(pool)
        try:
            is_existing = p.is_file()
        except OSError:
            is_existing = False
        if is_existing:
            if p.suffix.lower() == ".parquet":
                return _load_decoy_pool(p)
            raw = _read_smiles_file(p, smiles_col)
        elif len(p.name) <= 255 and p.suffix.lower() in (_FILE_SUFFIXES | {".parquet"}):
            raise FileNotFoundError(f"Decoy pool file not found: {p}")
        else:
            raw = [pool]
    else:
        raw = _extract_raw_smiles(pool, smiles_col=smiles_col, param_name="pool")

    _, std_smiles, std_mols, _, _ = _standardize_entries(raw, uncharge=uncharge, deduplicate=True)

    return _build_decoy_pool_from_mols(
        std_smiles,
        std_mols,
        fp_radius=fp_radius,
        fp_bits=fp_bits,
        include_sa=include_sa,
        uncharge=uncharge,
        num_threads=num_threads,
    )


@dataclass
class _FilteredPool:
    """Candidate pool subset that survived exact-SMILES, max-Tanimoto, and scaffold exclusion."""

    df: pd.DataFrame
    fps_packed: np.ndarray
    max_tanimoto: np.ndarray
    n_pool_total: int
    n_after_exact_excl: int
    n_after_tanimoto: int
    n_after_scaffold: int

    def __len__(self) -> int:
        return len(self.df)


def _filter_pool_against_actives(
    pool: _DecoyPool,
    prepared_actives: _PreparedActives,
    *,
    max_tanimoto: float,
    exclude_scaffolds: bool,
    exclude_smiles_set: set[str],
    gpu: bool = True,
    backend: str | None = None,
    device: str | None = None,
) -> _FilteredPool:
    """
    Filter a candidate pool globally against all actives by dropping exact SMILES matches against
    actives or optional exclude_smiles, rejecting candidates with max-Tanimoto > max_tanimoto
    across all actives (never mean), and optionally removing shared non-empty Bemis-Murcko scaffolds.
    :param pool: _DecoyPool
        Candidate pool to screen.
    :param prepared_actives: _PreparedActives
        Standardized active set with fingerprints and scaffolds.
    :param max_tanimoto: float
        Maximum allowed nearest-active Morgan Tanimoto similarity.
    :param exclude_scaffolds: bool
        When True, reject candidates sharing any non-empty Bemis-Murcko scaffold with an active.
    :param exclude_smiles_set: set[str]
        Optional canonical SMILES set (e.g. weak binders or training molecules) to exclude.
    :param gpu: bool
        Whether to evaluate the similarity matrix on MLX GPU when available.
    :return: _FilteredPool
        Surviving candidates, their packed fingerprints, max active Tanimoto values, and filter counts.
    """
    n_total = len(pool)
    nbytes = pool.fps_packed.shape[1]
    if n_total == 0:
        return _FilteredPool(
            df=pool.df.iloc[:0].copy(),
            fps_packed=np.empty((0, nbytes), dtype=np.uint8),
            max_tanimoto=np.empty(0, dtype=np.float32),
            n_pool_total=0,
            n_after_exact_excl=0,
            n_after_tanimoto=0,
            n_after_scaffold=0,
        )

    blocked_smiles = set(prepared_actives.df["smiles"].tolist()) | exclude_smiles_set
    smiles_series = pool.df["smiles"]
    mask_exact = (~smiles_series.isin(blocked_smiles) & ~smiles_series.duplicated(keep="first")).to_numpy()
    idx_exact = np.flatnonzero(mask_exact)
    n_after_exact = int(idx_exact.size)

    if n_after_exact == 0:
        return _FilteredPool(
            df=pool.df.iloc[:0].copy(),
            fps_packed=np.empty((0, nbytes), dtype=np.uint8),
            max_tanimoto=np.empty(0, dtype=np.float32),
            n_pool_total=n_total,
            n_after_exact_excl=0,
            n_after_tanimoto=0,
            n_after_scaffold=0,
        )

    fps_exact = np.ascontiguousarray(pool.fps_packed[idx_exact])
    max_sims = _compute_max_tanimoto_against_reference(
        fps_exact,
        prepared_actives.fps_packed,
        nbits=pool.fp_bits,
        gpu=gpu,
        backend=backend,
        device=device,
    )
    # Use a tiny float32 tolerance only for exact boundary representation (e.g. 0.25)
    keep_tan = max_sims <= (float(max_tanimoto) + 1e-7)
    idx_tan_rel = np.flatnonzero(keep_tan)
    n_after_tan = int(idx_tan_rel.size)

    if n_after_tan == 0:
        return _FilteredPool(
            df=pool.df.iloc[:0].copy(),
            fps_packed=np.empty((0, nbytes), dtype=np.uint8),
            max_tanimoto=np.empty(0, dtype=np.float32),
            n_pool_total=n_total,
            n_after_exact_excl=n_after_exact,
            n_after_tanimoto=0,
            n_after_scaffold=0,
        )

    idx_tan = idx_exact[idx_tan_rel]
    sims_tan = max_sims[idx_tan_rel]

    if exclude_scaffolds:
        active_scaffolds = {s for s in prepared_actives.df["scaffold"].tolist() if isinstance(s, str) and s}
        if active_scaffolds:
            cand_scafs = pool.df["scaffold"].iloc[idx_tan]
            keep_scaf = ~cand_scafs.isin(active_scaffolds).to_numpy()
            idx_final = idx_tan[keep_scaf]
            sims_final = sims_tan[keep_scaf]
        else:
            idx_final = idx_tan
            sims_final = sims_tan
    else:
        idx_final = idx_tan
        sims_final = sims_tan

    df_final = pool.df.iloc[idx_final].reset_index(drop=True)
    fps_final = np.ascontiguousarray(pool.fps_packed[idx_final])
    return _FilteredPool(
        df=df_final,
        fps_packed=fps_final,
        max_tanimoto=np.ascontiguousarray(sims_final, dtype=np.float32),
        n_pool_total=n_total,
        n_after_exact_excl=n_after_exact,
        n_after_tanimoto=n_after_tan,
        n_after_scaffold=len(df_final),
    )


def _concat_filtered_pools(results: Sequence[_FilteredPool]) -> _FilteredPool:
    """
    Concatenate multiple filtered pool chunks, deduplicating surviving SMILES while accumulating counts.
    :param results: Sequence[_FilteredPool]
        Sequence of filtered pool chunks.
    :return: _FilteredPool
        Merged deduplicated filtered pool.
    """
    non_empty = [r for r in results if len(r) > 0]
    n_pool_total = sum(r.n_pool_total for r in results)
    n_after_exact = sum(r.n_after_exact_excl for r in results)
    n_after_tan = sum(r.n_after_tanimoto for r in results)
    n_after_scaf = sum(r.n_after_scaffold for r in results)
    if not non_empty:
        base = results[0]
        return _FilteredPool(
            df=base.df.iloc[:0].copy(),
            fps_packed=base.fps_packed[:0].copy(),
            max_tanimoto=base.max_tanimoto[:0].copy(),
            n_pool_total=n_pool_total,
            n_after_exact_excl=n_after_exact,
            n_after_tanimoto=n_after_tan,
            n_after_scaffold=n_after_scaf,
        )
    if len(non_empty) == 1:
        r = non_empty[0]
        return _FilteredPool(
            df=r.df,
            fps_packed=r.fps_packed,
            max_tanimoto=r.max_tanimoto,
            n_pool_total=n_pool_total,
            n_after_exact_excl=n_after_exact,
            n_after_tanimoto=n_after_tan,
            n_after_scaffold=n_after_scaf,
        )
    comb_df = pd.concat([r.df for r in non_empty], ignore_index=True)
    comb_fps = np.vstack([r.fps_packed for r in non_empty])
    comb_sims = np.concatenate([r.max_tanimoto for r in non_empty])
    keep = ~comb_df["smiles"].duplicated(keep="first").to_numpy()
    return _FilteredPool(
        df=comb_df.loc[keep].reset_index(drop=True),
        fps_packed=np.ascontiguousarray(comb_fps[keep]),
        max_tanimoto=np.ascontiguousarray(comb_sims[keep]),
        n_pool_total=n_pool_total,
        n_after_exact_excl=n_after_exact,
        n_after_tanimoto=n_after_tan,
        n_after_scaffold=int(keep.sum()),
    )
