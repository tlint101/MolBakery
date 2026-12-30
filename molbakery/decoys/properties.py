"""2D standardization, RDKit physicochemical descriptors, fingerprints, and scaffolds for MolBakery.char()."""

from __future__ import annotations

import math
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

from molbakery.descriptors import _has_batch_rdkit_properties

try:
    from rdkit.Contrib.SA_Score import sascorer  # type: ignore
except ImportError:
    sascorer = None

SmilesInput = str | Path | Sequence[str] | set[str] | pd.Series | pd.DataFrame

BASE_MATCH_PROPS: tuple[str, ...] = (
    "MW",
    "LogP",
    "RotatableBonds",
    "HBA",
    "HBD",
    "FormalCharge",
)

DEFAULT_MATCH_PROPS: tuple[str, ...] = (
    "MW",
    "LogP",
    "RotatableBonds",
    "HBA",
    "HBD",
    "FormalCharge",
    "SA_Score",
)

ALL_DECOY_PROPS: tuple[str, ...] = (
    "MW",
    "LogP",
    "RotatableBonds",
    "HBA",
    "HBD",
    "FormalCharge",
    "TPSA",
    "RingCount",
    "SA_Score",
)

# Output descriptor ordering consistent with molbakery.descriptors.DESCRIPTOR_COLUMNS
_OUTPUT_DESCRIPTOR_ORDER: tuple[str, ...] = (
    "MW",
    "LogP",
    "SA_Score",
    "HBD",
    "HBA",
    "RotatableBonds",
    "FormalCharge",
    "TPSA",
    "RingCount",
)

# Base half-windows for property matching. FormalCharge uses exact +/-0 first before relaxing to +/-1.
DEFAULT_PROPERTY_WINDOWS: dict[str, float] = {
    "MW": 20.0,
    "LogP": 0.5,
    "RotatableBonds": 1.0,
    "HBA": 1.0,
    "HBD": 1.0,
    "FormalCharge": 1.0,
    "SA_Score": 0.5,
    "TPSA": 15.0,
    "RingCount": 1.0,
}

# Verified exact numerical parity (< 1e-6) against molbakery.descriptors.calculate_descriptors()
_RDKIT_PROP_SPEC: tuple[tuple[str, str], ...] = (
    ("MW", "amw"),
    ("LogP", "CrippenClogP"),
    ("RotatableBonds", "NumRotatableBonds"),
    ("HBA", "NumHBA"),
    ("HBD", "NumHBD"),
    ("TPSA", "tpsa"),
    ("RingCount", "NumRings"),
)
_RDKIT_PROP_COL_INDEX: dict[str, int] = {name: i for i, (name, _) in enumerate(_RDKIT_PROP_SPEC)}


@lru_cache(maxsize=1)
def _rdkit_properties_calc() -> rdMolDescriptors.Properties:
    """
    Build and cache the RDKit Properties calculator for 2D decoy descriptors.
    :return: rdMolDescriptors.Properties
        Cached property calculator instance.
    """
    return rdMolDescriptors.Properties([rd_name for _, rd_name in _RDKIT_PROP_SPEC])


def _compute_decoy_properties(
    mols: Sequence[Chem.Mol],
    *,
    columns: Sequence[str] | None = None,
    include_sa: bool = False,
    num_threads: int = 0,
) -> pd.DataFrame:
    """
    Compute 2D decoy matching properties for a sequence of sanitized RDKit Mol objects.
    Automatically uses RDKit's multithreaded batch Properties.ComputeProperties(mols, numThreads=N)
    when available (nanobind builds >= 2026.09.3) and falls back cleanly to single-mol
    Properties.ComputeProperties(mol) on earlier builds (e.g. 2026.9.1) with identical values.
    :param mols: Sequence[Chem.Mol]
        Non-null RDKit Mol objects.
    :param columns: Sequence[str] | None
        Explicit subset/order of property columns to return. Defaults to ALL_DECOY_PROPS when
        include_sa=True else the 8 fast properties (BASE_MATCH_PROPS + ("TPSA", "RingCount")).
    :param include_sa: bool
        Whether to include SA_Score when columns is None.
    :param num_threads: int
        Thread count for RDKit batch execution (0 = all hardware threads, >0 = exact count).
    :return: pd.DataFrame
        Float/int DataFrame with exact column names matching molbakery.descriptors.
    """
    if columns is None:
        target_cols = ALL_DECOY_PROPS if include_sa else (*BASE_MATCH_PROPS, "TPSA", "RingCount")
    else:
        target_cols = tuple(columns)

    valid_known = set(ALL_DECOY_PROPS)
    unknown = [c for c in target_cols if c not in valid_known]
    if unknown:
        raise ValueError(f"Unknown decoy property column(s) {unknown}; choose from {ALL_DECOY_PROPS}")

    mol_list = list(mols)
    if not mol_list:
        return pd.DataFrame(columns=list(target_cols))
    if any(m is None for m in mol_list):
        raise ValueError("mols must not contain None entries; filter invalid SMILES before computing properties.")

    n = len(mol_list)
    data: dict[str, np.ndarray] = {}

    need_rdkit = any(c in _RDKIT_PROP_COL_INDEX for c in target_cols)
    if need_rdkit:
        calc = _rdkit_properties_calc()
        if _has_batch_rdkit_properties():
            mat = np.asarray(calc.ComputeProperties(mol_list, numThreads=num_threads), dtype=np.float64)
        else:
            mat = np.empty((n, len(_RDKIT_PROP_SPEC)), dtype=np.float64)
            for i, m in enumerate(mol_list):
                mat[i] = calc.ComputeProperties(m)
        for col in target_cols:
            if col in _RDKIT_PROP_COL_INDEX:
                idx = _RDKIT_PROP_COL_INDEX[col]
                if col in ("RotatableBonds", "HBA", "HBD", "RingCount"):
                    data[col] = np.rint(mat[:, idx]).astype(np.int64)
                else:
                    data[col] = mat[:, idx]

    if "FormalCharge" in target_cols:
        data["FormalCharge"] = np.fromiter(
            (Chem.GetFormalCharge(m) for m in mol_list), dtype=np.int64, count=n
        )

    if "SA_Score" in target_cols:
        if sascorer is None:
            raise RuntimeError("RDKit Contrib.SA_Score.sascorer is unavailable; cannot compute SA_Score.")
        data["SA_Score"] = np.fromiter(
            (sascorer.calculateScore(m) for m in mol_list), dtype=np.float64, count=n
        )

    return pd.DataFrame({col: data[col] for col in target_cols})


def _compute_morgan_fingerprints(
    mols: Sequence[Chem.Mol],
    *,
    radius: int = 2,
    nbits: int = 2048,
    use_features: bool = False,
    num_threads: int | None = None,
) -> list[DataStructs.ExplicitBitVect]:
    """
    Compute binary Morgan fingerprints (ECFP when use_features=False, FCFP when use_features=True)
    using RDKit's rdFingerprintGenerator API with C++ multithreading.
    :param mols: Sequence[Chem.Mol]
        Non-null RDKit Mol objects.
    :param radius: int
        Morgan fingerprint radius (2 = ECFP4/FCFP4, 3 = ECFP6/FCFP6).
    :param nbits: int
        Bit vector length (default 2048).
    :param use_features: bool
        When True, use pharmacophore feature atom invariants (FCFP).
    :param num_threads: int | None
        Number of worker threads; None defaults to all available CPU cores.
    :return: list[DataStructs.ExplicitBitVect]
        One ExplicitBitVect per input molecule.
    """
    if isinstance(radius, bool) or not isinstance(radius, int) or radius < 0:
        raise ValueError(f"radius must be an integer >= 0, got {radius!r}")
    if isinstance(nbits, bool) or not isinstance(nbits, int) or nbits < 1:
        raise ValueError(f"nbits must be an integer >= 1, got {nbits!r}")
    mol_list = list(mols)
    if not mol_list:
        return []
    if any(m is None for m in mol_list):
        raise ValueError("mols must not contain None entries.")

    if num_threads is None:
        num_threads = max(1, os.cpu_count() or 1)

    if use_features:
        inv_gen = rdFingerprintGenerator.GetMorganFeatureAtomInvGen()
        fp_gen = rdFingerprintGenerator.GetMorganGenerator(
            radius=radius, fpSize=nbits, atomInvariantsGenerator=inv_gen
        )
    else:
        fp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=nbits)
    return list(fp_gen.GetFingerprints(mol_list, numThreads=num_threads))


def _pack_fingerprints(fps: Sequence[DataStructs.ExplicitBitVect]) -> np.ndarray:
    """
    Pack RDKit ExplicitBitVects into a compact little-endian uint8 matrix.
    :param fps: Sequence[DataStructs.ExplicitBitVect]
        Sequence of equal-length binary fingerprints.
    :return: np.ndarray
        Contiguous uint8 array of shape (N, ceil(nbits / 8)).
    """
    fp_list = list(fps)
    if not fp_list:
        return np.empty((0, 0), dtype=np.uint8)
    raw = b"".join(DataStructs.BitVectToBinaryText(f) for f in fp_list)
    return np.frombuffer(raw, dtype=np.uint8).reshape(len(fp_list), -1).copy()


def _unpack_fingerprints(packed: np.ndarray, nbits: int = 2048, dtype=np.float32) -> np.ndarray:
    """
    Unpack little-endian uint8 fingerprint rows back into a dense 0/1 array.
    :param packed: np.ndarray
        2D uint8 array of packed fingerprint bytes.
    :param nbits: int
        Original bit length to slice after unpacking.
    :param dtype: np.dtype
        Target NumPy dtype for the dense bit matrix.
    :return: np.ndarray
        Dense binary array of shape (N, nbits).
    """
    if packed.ndim != 2:
        raise ValueError(f"packed must be a 2D array, got shape {packed.shape}")
    if packed.shape[0] == 0:
        return np.empty((0, nbits), dtype=dtype)
    bits = np.unpackbits(packed, axis=1, bitorder="little")[:, :nbits]
    return bits.astype(dtype, copy=False)


def _normalize_device_hint(device: Any) -> str | None:
    """Normalize an optional device hint (str or torch.device) to lowercase, or None."""
    if device is None:
        return None
    norm = str(device).strip().lower()
    return norm or None


@lru_cache(maxsize=1)
def _largest_fragment_chooser() -> rdMolStandardize.LargestFragmentChooser:
    """
    Create and cache RDKit's LargestFragmentChooser configured to prefer organic fragments.
    :return: rdMolStandardize.LargestFragmentChooser
        Cached fragment chooser instance.
    """
    return rdMolStandardize.LargestFragmentChooser(preferOrganic=True)


@lru_cache(maxsize=1)
def _uncharger() -> rdMolStandardize.Uncharger:
    """
    Create and cache RDKit's Uncharger for neutralizing ionizable functional groups.
    :return: rdMolStandardize.Uncharger
        Cached uncharger instance.
    """
    return rdMolStandardize.Uncharger()


def _standardize_mol_2d(
    mol_or_smiles: str | Chem.Mol,
    *,
    uncharge: bool = True,
    _single_fragment: bool = False,
    _already_sanitized: bool = False,
) -> tuple[str, Chem.Mol] | None:
    """
    Standardize a 2D small molecule identically across active sets and candidate decoy pools:
    parse SMILES if needed, reject empty or dummy-containing molecules, keep the largest organic
    fragment (desalt counterions), optionally neutralize ionizable groups (preserving permanent
    charges such as quaternary ammoniums), sanitize, and canonicalize SMILES.
    :param mol_or_smiles: str | Chem.Mol
        Input SMILES string or RDKit Mol object.
    :param uncharge: bool
        When True, neutralize ionizable functional groups via RDKit Uncharger.
    :param _single_fragment: bool
        Internal fast-path hint when caller already verified len(Chem.GetMolFrags(mol)) == 1.
    :param _already_sanitized: bool
        Internal fast-path hint when caller already passed a sanitized RDKit Mol.
    :return: tuple[str, Chem.Mol] | None
        (canonical_smiles, standardized_mol), or None if the input is invalid.
    """
    if isinstance(mol_or_smiles, str):
        smi = mol_or_smiles.strip()
        if not smi:
            return None
        mol = Chem.MolFromSmiles(smi)
        sanitized = True
        single_frag = "." not in smi
    elif isinstance(mol_or_smiles, Chem.Mol):
        mol = mol_or_smiles
        sanitized = _already_sanitized
        single_frag = _single_fragment
    else:
        return None

    if mol is None or mol.GetNumAtoms() == 0:
        return None

    # Single atom pass to reject dummy atoms and detect formal charges
    has_charge = False
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 0:
            return None
        if uncharge and not has_charge and atom.GetFormalCharge() != 0:
            has_charge = True

    # Only invoke LargestFragmentChooser when disconnected (fast path for single-fragment outputs)
    if not single_frag and len(Chem.GetMolFrags(mol)) > 1:
        mol = _largest_fragment_chooser().choose(mol)
        if mol is None or mol.GetNumAtoms() == 0:
            return None
        sanitized = False
        has_charge = uncharge and any(atom.GetFormalCharge() != 0 for atom in mol.GetAtoms())

    # Only invoke Uncharger when any atom carries a non-zero formal charge
    if has_charge:
        with rdBase.BlockLogs():  # to silence log printing in terminal
            mol = _uncharger().uncharge(mol)
        if mol is None or mol.GetNumAtoms() == 0:
            return None
        sanitized = False

    if not sanitized:
        try:
            Chem.SanitizeMol(mol)
        except Exception:
            return None

    canonical = Chem.MolToSmiles(mol, canonical=True)
    if not canonical or "." in canonical:
        return None
    return canonical, mol


def _standardize_entries(
    raw_values: Sequence[Any],
    *,
    uncharge: bool = True,
    deduplicate: bool = False,
) -> tuple[list[int], list[str], list[Chem.Mol], int, int]:
    """
    Standardize a sequence of raw SMILES or RDKit Mol entries via _standardize_mol_2d(),
    skipping None/NaN/invalid/dummy-containing entries and optionally deduplicating by
    canonical SMILES (keeping first occurrence).
    :param raw_values: Sequence[Any]
        Raw SMILES strings, RDKit Mols, or mixed/nullable entries.
    :param uncharge: bool
        Whether to neutralize ionizable functional groups during 2D standardization.
    :param deduplicate: bool
        When True, keep only the first occurrence of each standardized canonical SMILES.
    :return: tuple[list[int], list[str], list[Chem.Mol], int, int]
        (kept_indices, canonical_smiles, standardized_mols, n_invalid, n_duplicates).
    """
    seen: set[str] = set()
    kept_indices: list[int] = []
    std_smiles: list[str] = []
    std_mols: list[Chem.Mol] = []
    n_invalid = 0
    n_duplicates = 0

    for idx, entry in enumerate(raw_values):
        if entry is None or (isinstance(entry, float) and math.isnan(entry)):
            n_invalid += 1
            continue
        std = _standardize_mol_2d(entry, uncharge=uncharge)
        if std is None:
            n_invalid += 1
            continue
        canon, mol = std
        if deduplicate:
            if canon in seen:
                n_duplicates += 1
                continue
            seen.add(canon)
        kept_indices.append(idx)
        std_smiles.append(canon)
        std_mols.append(mol)

    return kept_indices, std_smiles, std_mols, n_invalid, n_duplicates


def _compute_murcko_scaffolds(mols: Sequence[Chem.Mol]) -> list[str]:
    """
    Extract canonical Bemis-Murcko scaffold SMILES for each molecule.
    :param mols: Sequence[Chem.Mol]
        RDKit Mol objects.
    :return: list[str]
        Canonical Murcko scaffold SMILES per molecule ("" for acyclic molecules).
    """
    return [MurckoScaffold.MurckoScaffoldSmiles(mol=m) for m in mols]
