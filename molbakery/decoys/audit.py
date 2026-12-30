"""Decoy quality auditing (DOE, Doppelganger, PAINS), plotting, report export, and char() orchestration."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np
import pandas as pd
from rdkit import Chem
from tqdm import tqdm

if TYPE_CHECKING:
    from molbakery.inference import MolBakery

from .butina import _cluster_decoys_butina, _resolve_butina_backend
from .pool import (
    _DecoyPool,
    _FilteredPool,
    _PreparedActives,
    _build_decoy_pool_from_mols,
    _compute_max_tanimoto_against_reference,
    _concat_filtered_pools,
    _ensure_pool_features,
    _extract_raw_smiles,
    _filter_pool_against_actives,
    _load_actives,
    _normalize_pool_source,
    _parse_exclude_smiles,
    _resolve_smiles_column,
    _save_decoy_pool,
)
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
)
from .selection import (
    _count_tier0_coverage,
    _eligible_pool_indices_for_butina,
    _resolve_match_props,
    _resolve_property_windows,
    _select_property_matched_decoys,
)


@dataclass
class DecoyReport:
    """
    Audit report stored on MolBakery.last_decoy_report after calling MolBakery.char(), containing
    the per-active yield analysis DataFrame, dataset-level quality metrics dict, and run settings.
    """

    analysis: pd.DataFrame
    metrics: dict[str, Any]
    settings: dict[str, Any] = field(default_factory=dict)

    def save(self, decoys_df: pd.DataFrame, output_dir: str | Path) -> dict[str, Path]:
        """
        Write Generated_decoys.csv, Decoys_analysis.csv, and Decoys_setting.csv to output_dir.
        :param decoys_df: pd.DataFrame
            Selected decoys DataFrame returned by _generate_decoys() or MolBakery.char().
        :param output_dir: str | Path
            Directory where the three audit CSV files will be written.
        :return: dict[str, Path]
            Mapping of {"decoys", "analysis", "settings"} to written file paths.
        """
        return _save_decoy_report(decoys_df, self, output_dir)


def _compute_doe_score(
    active_props: np.ndarray,
    decoy_props: np.ndarray,
) -> float | None:
    """
    Compute Deviation from Optimal Embedding (DOE; Bauer et al., JCIM 2013) across matched
    physicochemical properties by min-max normalizing actives and decoys jointly, ranking all
    other actives (label 1) and decoys (label 0) by Euclidean closeness to each anchor active,
    and averaging |ROC-AUC_i - 0.5| across all actives.
    :param active_props: np.ndarray
        2D array of shape (N_actives, P) holding matched descriptor values for actives.
    :param decoy_props: np.ndarray
        2D array of shape (N_decoys, P) holding matched descriptor values for selected decoys.
    :return: float | None
        DOE score in [0.0, 0.5] (<= 0.10 excellent, <= 0.20 acceptable), or None if N_actives < 2
        or N_decoys < 1.
    """
    from sklearn.metrics import roc_auc_score

    act = np.asarray(active_props, dtype=np.float64)
    dec = np.asarray(decoy_props, dtype=np.float64)
    if act.ndim != 2 or dec.ndim != 2:
        raise ValueError("active_props and decoy_props must be 2D arrays.")
    n_act, n_dec = act.shape[0], dec.shape[0]
    if n_act < 2 or n_dec < 1:
        return None
    if act.shape[1] != dec.shape[1]:
        raise ValueError(f"Property dimension mismatch: actives={act.shape[1]} vs decoys={dec.shape[1]}.")

    combined = np.vstack([act, dec])
    if not np.all(np.isfinite(combined)):
        act = act[np.all(np.isfinite(act), axis=1)]
        dec = dec[np.all(np.isfinite(dec), axis=1)]
        n_act, n_dec = act.shape[0], dec.shape[0]
        if n_act < 2 or n_dec < 1:
            return None
        combined = np.vstack([act, dec])
    col_min = np.min(combined, axis=0)
    col_max = np.max(combined, axis=0)
    span = col_max - col_min
    varying = np.isfinite(span) & (span > 0.0)
    if not np.any(varying):
        return 0.0

    norm = (combined[:, varying] - col_min[varying]) / span[varying]
    act_norm = norm[:n_act]
    dec_norm = norm[n_act:]

    y_true = np.empty((n_act - 1) + n_dec, dtype=np.int8)
    y_true[: n_act - 1] = 1
    y_true[n_act - 1 :] = 0

    deviations = np.empty(n_act, dtype=np.float64)
    for i in range(n_act):
        other_act = np.delete(act_norm, i, axis=0)
        others = np.vstack([other_act, dec_norm])
        dists = np.linalg.norm(others - act_norm[i], axis=1)
        auc = float(roc_auc_score(y_true, -dists))
        deviations[i] = abs(auc - 0.5)
    return float(np.mean(deviations))


def _compute_internal_decoy_diversity(
    decoy_fps_packed: np.ndarray,
    *,
    nbits: int = 2048,
    max_sample: int = 2000,
    seed: int = 42,
) -> tuple[float | None, float | None]:
    """
    Compute mean and median pairwise ECFP Tanimoto similarity across selected decoys, subsampling
    reproducibly when the decoy count exceeds max_sample.
    :param decoy_fps_packed: np.ndarray
        Packed uint8 Morgan fingerprints for selected decoys.
    :param nbits: int
        Fingerprint length in bits.
    :param max_sample: int
        Maximum decoy subset size for pairwise matrix evaluation.
    :param seed: int
        Random seed used when subsampling.
    :return: tuple[float | None, float | None]
        (mean_pairwise_tanimoto, median_pairwise_tanimoto), or (None, None) if fewer than 2 decoys.
    """
    n = int(decoy_fps_packed.shape[0])
    if n < 2:
        return None, None
    if n > max_sample:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n, size=max_sample, replace=False)
        sample_packed = decoy_fps_packed[idx]
    else:
        sample_packed = decoy_fps_packed

    dense = _unpack_fingerprints(sample_packed, nbits=nbits, dtype=np.float32)
    counts = dense.sum(axis=1)
    inter = dense @ dense.T
    denom = counts[:, None] + counts[None, :] - inter
    sim = np.where(denom > 0.0, inter / np.maximum(denom, 1.0), 0.0)
    triu = sim[np.triu_indices(len(sample_packed), k=1)]
    return float(np.mean(triu)), float(np.median(triu))


def _pains_alert_stats(mols: Sequence[Chem.Mol]) -> tuple[int, float]:
    """
    Count PAINS substructure hits as a diagnostic metric (never used to filter or drop decoys).
    :param mols: Sequence[Chem.Mol]
        RDKit Mol objects to evaluate.
    :return: tuple[int, float]
        (hit_count, hit_rate) where hit_rate is hit_count / len(mols).
    """
    if not mols:
        return 0, 0.0
    from molbakery.descriptors import passes_filters, resolve_filters

    pains_filters = resolve_filters("PAINS")
    hits = sum(1 for m in mols if not passes_filters(m, pains_filters)[0])
    return hits, float(hits / len(mols))


def _audit_decoys_impl(
    actives: SmilesInput | None,
    decoys: SmilesInput,
    *,
    match_props: Sequence[str] | None = None,
    include_sa: bool = True,
    fp_radius: int = 2,
    fp_bits: int = 2048,
    smiles_col: str = "smiles",
    uncharge: bool = True,
    seed: int = 42,
    num_threads: int = 0,
    gpu: bool = True,
    backend: str | None = None,
    device: str | None = None,
    prepared_actives: _PreparedActives | None = None,
    decoy_mols: list[Chem.Mol] | None = None,
    decoy_fps_packed: np.ndarray | None = None,
    decoy_fcfp4_packed: np.ndarray | None = None,
    max_active_ecfp: np.ndarray | None = None,
    max_active_fcfp4: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Internal implementation of decoy quality auditing supporting precomputed active/decoy features.
    :param actives: str | Path | Sequence[str] | set[str] | pd.Series | pd.DataFrame | None
        Active molecules (ignored when prepared_actives is provided).
    :param decoys: str | Path | Sequence[str] | set[str] | pd.Series | pd.DataFrame
        Generated decoys DataFrame or SMILES sequence/file.
    :param match_props: Sequence[str] | None
        Property names evaluated for DOE.
    :param include_sa: bool
        Whether to include SA_Score when match_props is None.
    :param fp_radius: int
        Morgan fingerprint radius for ECFP Doppelganger and internal diversity.
    :param fp_bits: int
        Morgan fingerprint length in bits.
    :param smiles_col: str
        SMILES column name for DataFrame/CSV inputs.
    :param uncharge: bool
        Whether to neutralize ionizable groups when standardizing raw SMILES.
    :param seed: int
        Random seed for internal diversity subsampling.
    :param num_threads: int
        Thread count for RDKit descriptor and fingerprint computation.
    :param gpu: bool
        Whether to run Tanimoto matrices on MLX GPU when available.
    :param prepared_actives: _PreparedActives | None
        Optional precomputed _PreparedActives object.
    :param decoy_mols: list[Chem.Mol] | None
        Optional pre-parsed RDKit Mol list for decoys.
    :param decoy_fps_packed: np.ndarray | None
        Optional precomputed packed ECFP fingerprints for decoys.
    :param decoy_fcfp4_packed: np.ndarray | None
        Optional precomputed packed FCFP4 fingerprints for decoys.
    :param max_active_ecfp: np.ndarray | None
        Optional precomputed nearest-active ECFP Tanimoto vector (only reused by _generate_decoys).
    :param max_active_fcfp4: np.ndarray | None
        Optional precomputed nearest-active FCFP4 Tanimoto vector (only reused by _generate_decoys).
    :return: dict[str, Any]
        Dictionary of decoy quality metrics and warnings.
    """
    resolved_props = _resolve_match_props(match_props, include_sa=include_sa)
    need_sa = "SA_Score" in resolved_props

    prep_act = prepared_actives
    if prep_act is None:
        prep_act = _load_actives(
            actives,
            smiles_col=smiles_col,
            fp_radius=fp_radius,
            fp_bits=fp_bits,
            include_sa=need_sa,
            uncharge=uncharge,
            num_threads=num_threads,
        )

    precomputed_mols = decoy_mols is not None
    if isinstance(decoys, pd.DataFrame):
        smi_c = _resolve_smiles_column(decoys, smiles_col)
        if precomputed_mols:
            decoy_df = decoys
            dec_mols = decoy_mols
        else:
            kept_idx, std_smis, dec_mols, _, _ = _standardize_entries(
                decoys[smi_c].tolist(), uncharge=uncharge, deduplicate=False
            )
            decoy_df = decoys.iloc[kept_idx].reset_index(drop=True).copy()
            decoy_df[smi_c] = std_smis
    else:
        raw_dec = _extract_raw_smiles(decoys, smiles_col=smiles_col, param_name="decoys")
        _, std_smis, std_mols, _, _ = _standardize_entries(raw_dec, uncharge=uncharge, deduplicate=False)
        smi_c = smiles_col
        decoy_df = pd.DataFrame({smi_c: std_smis})
        dec_mols = decoy_mols if precomputed_mols else std_mols

    n_act = len(prep_act)
    act_pains_count, act_pains_rate = _pains_alert_stats(prep_act.mols)

    def _empty_metrics() -> dict[str, Any]:
        return {
            "n_actives": n_act,
            "n_decoys": 0,
            "n_unique_decoys": 0,
            "n_unique_scaffolds": 0,
            "n_unique_clusters": 0 if "cluster_id" in decoy_df.columns else None,
            "match_props": list(resolved_props),
            "DOE": None,
            "Doppelganger_ECFP_mean": None,
            "Doppelganger_ECFP_max": None,
            "Doppelganger_FCFP4_mean": None,
            "Doppelganger_FCFP4_max": None,
            "internal_tanimoto_mean": None,
            "internal_tanimoto_median": None,
            "active_pains_count": act_pains_count,
            "active_pains_rate": act_pains_rate,
            "decoy_pains_count": 0,
            "decoy_pains_rate": 0.0,
            "warnings": ["No decoys were generated."],
        }

    n_dec = len(decoy_df)
    if n_dec == 0:
        return _empty_metrics()

    # Descriptors for matched properties:
    # - Internal _generate_decoys() path (precomputed_mols=True) already computed these from
    #   standardized RDKit Mols, so reuse finite columns and only recompute missing/non-finite ones.
    # - Standalone audit_decoys() (precomputed_mols=False) always computes fresh descriptors from
    #   the standardized dec_mols so pre-desalted, rounded, or foreign DataFrame columns never skew DOE.
    if precomputed_mols:
        need_recompute_cols: list[str] = []
        dec_prop_cols: dict[str, np.ndarray] = {}
        for prop in resolved_props:
            if prop not in decoy_df.columns:
                need_recompute_cols.append(prop)
                continue
            vals = pd.to_numeric(decoy_df[prop], errors="coerce").to_numpy(dtype=np.float64)
            if not np.all(np.isfinite(vals)):
                need_recompute_cols.append(prop)
            else:
                dec_prop_cols[prop] = vals
        if need_recompute_cols:
            comp = _compute_decoy_properties(dec_mols, columns=need_recompute_cols, num_threads=num_threads)
            for prop in need_recompute_cols:
                dec_prop_cols[prop] = comp[prop].to_numpy(dtype=np.float64)
        dec_props = np.column_stack([dec_prop_cols[prop] for prop in resolved_props])
    else:
        comp = _compute_decoy_properties(dec_mols, columns=resolved_props, num_threads=num_threads)
        dec_props = comp[list(resolved_props)].to_numpy(dtype=np.float64)
    act_props = prep_act.df[list(resolved_props)].to_numpy(dtype=np.float64)

    fp_threads = None if num_threads <= 0 else num_threads
    dec_fps = decoy_fps_packed
    if dec_fps is None:
        dec_fps = _pack_fingerprints(
            _compute_morgan_fingerprints(dec_mols, radius=fp_radius, nbits=fp_bits, use_features=False, num_threads=fp_threads)
        )
    dec_fcfp4 = decoy_fcfp4_packed
    if dec_fcfp4 is None:
        dec_fcfp4 = _pack_fingerprints(
            _compute_morgan_fingerprints(dec_mols, radius=2, nbits=2048, use_features=True, num_threads=fp_threads)
        )

    # Always recompute against prep_act unless exact precomputed vectors were supplied by _generate_decoys()
    max_ecfp = max_active_ecfp
    if max_ecfp is None:
        max_ecfp = _compute_max_tanimoto_against_reference(
            dec_fps, prep_act.fps_packed, nbits=fp_bits, gpu=gpu, backend=backend, device=device
        )

    max_fcfp4 = max_active_fcfp4
    if max_fcfp4 is None:
        max_fcfp4 = _compute_max_tanimoto_against_reference(
            dec_fcfp4, prep_act.fcfp4_packed, nbits=2048, gpu=gpu, backend=backend, device=device
        )

    doe = _compute_doe_score(act_props, dec_props)
    int_mean, int_median = _compute_internal_decoy_diversity(dec_fps, nbits=fp_bits, seed=seed)
    dec_pains_count, dec_pains_rate = _pains_alert_stats(dec_mols)

    n_unique_decoys = int(decoy_df[smi_c].nunique())
    if precomputed_mols and "scaffold" in decoy_df.columns:
        raw_scafs = decoy_df["scaffold"].tolist()
    else:
        raw_scafs = _compute_murcko_scaffolds(dec_mols)
    n_unique_scaffolds = len({s for s in raw_scafs if isinstance(s, str) and s})
    n_unique_clusters = int(decoy_df["cluster_id"].nunique()) if "cluster_id" in decoy_df.columns else None

    dg_ecfp_mean = float(np.mean(max_ecfp))
    dg_ecfp_max = float(np.max(max_ecfp))
    dg_fcfp4_mean = float(np.mean(max_fcfp4))
    dg_fcfp4_max = float(np.max(max_fcfp4))

    qc_warnings: list[str] = []
    if doe is not None and doe > 0.20:
        qc_warnings.append(
            f"DOE={doe:.3f} > 0.20 (poor physicochemical embedding — consider a larger pool or tighter windows)."
        )
    if dg_fcfp4_max >= 0.35:
        qc_warnings.append(
            f"Doppelganger_FCFP4_max={dg_fcfp4_max:.3f} >= 0.35 (potential bioisosteric analog near an active)."
        )

    return {
        "n_actives": n_act,
        "n_decoys": n_dec,
        "n_unique_decoys": n_unique_decoys,
        "n_unique_scaffolds": n_unique_scaffolds,
        "n_unique_clusters": n_unique_clusters,
        "match_props": list(resolved_props),
        "DOE": doe,
        "Doppelganger_ECFP_mean": dg_ecfp_mean,
        "Doppelganger_ECFP_max": dg_ecfp_max,
        "Doppelganger_FCFP4_mean": dg_fcfp4_mean,
        "Doppelganger_FCFP4_max": dg_fcfp4_max,
        "internal_tanimoto_mean": int_mean,
        "internal_tanimoto_median": int_median,
        "active_pains_count": act_pains_count,
        "active_pains_rate": act_pains_rate,
        "decoy_pains_count": dec_pains_count,
        "decoy_pains_rate": dec_pains_rate,
        "warnings": qc_warnings,
    }


def audit_decoys(
    actives: SmilesInput,
    decoys: SmilesInput,
    *,
    match_props: Sequence[str] | None = None,
    include_sa: bool = True,
    fp_radius: int = 2,
    fp_bits: int = 2048,
    smiles_col: str = "smiles",
    uncharge: bool = True,
    seed: int = 42,
    num_threads: int = 0,
    gpu: bool = True,
) -> dict[str, Any]:
    """
    Audit a generated decoy set against its actives on physicochemical embedding (DOE), structural
    and pharmacophore-feature nearest-active similarity (Doppelganger ECFP and FCFP4), internal
    decoy diversity, and diagnostic PAINS rates.
    Always recomputes nearest-active ECFP and FCFP4 similarities directly against the provided actives.
    :param actives: str | Path | Sequence[str] | set[str] | pd.Series | pd.DataFrame
        Active molecules as list/Series/DataFrame of SMILES or file path.
    :param decoys: str | Path | Sequence[str] | set[str] | pd.Series | pd.DataFrame
        Generated decoys as pd.DataFrame or sequence/file of SMILES.
    :param match_props: Sequence[str] | None
        Property names to evaluate for DOE; None uses DEFAULT_MATCH_PROPS (or BASE_MATCH_PROPS).
    :param include_sa: bool
        Whether to include SA_Score when match_props is None.
    :param fp_radius: int
        Morgan fingerprint radius for ECFP Doppelganger and internal diversity (default 2).
    :param fp_bits: int
        Morgan fingerprint length in bits.
    :param smiles_col: str
        SMILES column name when reading DataFrames or CSV/TSV files.
    :param uncharge: bool
        Whether to neutralize ionizable functional groups when standardizing raw SMILES inputs.
    :param seed: int
        Random seed for internal diversity subsampling.
    :param num_threads: int
        Thread count for RDKit descriptor and fingerprint computation (0 = all hardware threads).
    :param gpu: bool
        Whether to compute Tanimoto matrices on MLX GPU when available.
    :return: dict[str, Any]
        Dictionary of quality metrics and actionable warning messages.
    """
    return _audit_decoys_impl(
        actives=actives,
        decoys=decoys,
        match_props=match_props,
        include_sa=include_sa,
        fp_radius=fp_radius,
        fp_bits=fp_bits,
        smiles_col=smiles_col,
        uncharge=uncharge,
        seed=seed,
        num_threads=num_threads,
        gpu=gpu,
    )


def _save_decoy_report(
    decoys_df: pd.DataFrame,
    report: DecoyReport,
    output_dir: str | Path,
) -> dict[str, Path]:
    """
    Export the three decoy audit CSV tables (Generated_decoys.csv, Decoys_analysis.csv, and
    Decoys_setting.csv) to output_dir.
    :param decoys_df: pd.DataFrame
        Selected decoys DataFrame.
    :param report: DecoyReport
        Associated DecoyReport holding per-active analysis, metrics, and settings.
    :param output_dir: str | Path
        Destination directory (created automatically if it does not exist).
    :return: dict[str, Path]
        Mapping of {"decoys", "analysis", "settings"} to the written CSV paths.
    """
    dest = Path(output_dir)
    dest.mkdir(parents=True, exist_ok=True)

    decoys_path = dest / "Generated_decoys.csv"
    analysis_path = dest / "Decoys_analysis.csv"
    settings_path = dest / "Decoys_setting.csv"

    decoys_df.to_csv(decoys_path, index=False)
    report.analysis.to_csv(analysis_path, index=False)

    def _serialize(val: Any) -> Any:
        if isinstance(val, (list, tuple, dict)):
            return json.dumps(val)
        return val

    rows = [{"key": k, "value": _serialize(v)} for k, v in report.settings.items()]
    for k, v in report.metrics.items():
        rows.append({"key": f"metric.{k}", "value": _serialize(v)})
    pd.DataFrame(rows).to_csv(settings_path, index=False)

    return {"decoys": decoys_path, "analysis": analysis_path, "settings": settings_path}


def _print_decoy_summary(report: DecoyReport) -> None:
    """
    Print a concise console summary of decoy generation counts, quality metrics, and warnings.
    :param report: DecoyReport
        Completed audit report to display.
    :return: None
    """
    m = report.metrics
    if m.get("DOE") is not None:
        doe_str = f"{m['DOE']:.4f}"
    elif m.get("n_decoys", 0) == 0:
        doe_str = "N/A (no decoys)"
    else:
        doe_str = "N/A (single active)"
    ecfp_str = (
        f"mean={m['Doppelganger_ECFP_mean']:.3f}, max={m['Doppelganger_ECFP_max']:.3f}"
        if m.get("Doppelganger_ECFP_mean") is not None
        else "N/A"
    )
    fcfp_str = (
        f"mean={m['Doppelganger_FCFP4_mean']:.3f}, max={m['Doppelganger_FCFP4_max']:.3f}"
        if m.get("Doppelganger_FCFP4_mean") is not None
        else "N/A"
    )
    print(
        f"\n[Decoy Summary] Selected {m['n_decoys']} unique decoys for {m['n_actives']} active(s) "
        f"(pool={m.get('pool_total', '?')}, survivors={m.get('pool_survivors', '?')})"
    )
    print(f"  DOE (<=0.20)       : {doe_str}")
    print(f"  Doppelganger ECFP  : {ecfp_str}")
    print(f"  Doppelganger FCFP4 : {fcfp_str}")
    butina_tag = f" [{m['butina_backend']}]" if m.get("butina_backend") else ""
    print(
        f"  Internal Diversity : unique scaffolds={m['n_unique_scaffolds']}"
        + (f", unique clusters={m['n_unique_clusters']}" if m.get("n_unique_clusters") is not None else "")
        + butina_tag
    )
    print(
        f"  PAINS diagnostic   : actives {m['active_pains_rate'] * 100:.1f}% ({m['active_pains_count']}/{m['n_actives']}) | "
        f"decoys {m['decoy_pains_rate'] * 100:.1f}% ({m['decoy_pains_count']}/{m['n_decoys']})"
    )
    if m.get("n_shortfall_actives", 0) > 0:
        print(f"  Shortfall          : {m['n_shortfall_actives']}/{m['n_actives']} active(s) received fewer than target n_decoys")
    for w in m.get("warnings", []):
        print(f"  [WARNING] {w}")


def _generate_decoys(
    actives: SmilesInput,
    *,
    model: MolBakery | None = None,
    n_decoys: int = 50,
    max_tanimoto: float = 0.25,
    fp_radius: int = 2,
    fp_bits: int = 2048,
    match_props: Sequence[str] | None = None,
    include_sa: bool = True,
    property_windows: dict[str, float] | None = None,
    exclude_scaffolds: bool = True,
    exclude_smiles: SmilesInput | None = None,
    diversity_cutoff: float | None = 0.6,
    pool: _DecoyPool | SmilesInput | None = None,
    save_pool: str | Path | None = None,
    pool_size: int = 100_000,
    top_up: bool = False,
    batch_size: int = 128,
    temp: float = 1.0,
    max_widening_steps: int = 10,
    widening_rate: float = 1.1,
    seed: int | None = None,
    smiles_col: str = "smiles",
    uncharge: bool = True,
    num_threads: int = 0,
    output_dir: str | Path | None = None,
    verbose: bool = True,
    gpu: bool = True,
    backend: str | None = None,
    device: str | None = None,
) -> tuple[pd.DataFrame, DecoyReport]:
    """
    Generate 2D property-matched, structurally dissimilar decoys for a set of active ligands.
    Standardizes actives and candidate pools identically, excludes exact SMILES, high-Tanimoto
    analogs across all actives, and shared Bemis-Murcko scaffolds, clusters surviving candidates
    by internal Butina similarity, matches physicochemical properties with exact-charge-first
    gentle adaptive widening and global one-decoy-one-owner assignment, and computes full DOE,
    Doppelganger (ECFP/FCFP4), diversity, and diagnostic PAINS metrics.
    :param actives: str | Path | Sequence[str] | set[str] | pd.Series | pd.DataFrame
        Active molecules only, as list/Series/DataFrame of SMILES or .csv/.tsv/.smi/.txt path.
    :param model: MolBakery | None
        Loaded pretrained base MolBakery (required when pool is None or top_up=True).
    :param n_decoys: int
        Target number of unique decoys to generate per active molecule.
    :param max_tanimoto: float
        Maximum allowed nearest-active Morgan Tanimoto similarity across all actives.
    :param fp_radius: int
        Morgan fingerprint radius (2 = ECFP4 default, 3 = ECFP6).
    :param fp_bits: int
        Morgan fingerprint length in bits.
    :param match_props: Sequence[str] | None
        Custom list of properties from ALL_DECOY_PROPS to match; None uses the 7-property default
        (MW, LogP, RotatableBonds, HBA, HBD, FormalCharge, SA_Score) or 6 without SA_Score.
    :param include_sa: bool
        Whether to include SA_Score in the default match_props when match_props is None.
    :param property_windows: dict[str, float] | None
        Optional per-property base half-window overrides.
    :param exclude_scaffolds: bool
        When True, exclude candidates sharing any non-empty Bemis-Murcko scaffold with an active.
    :param exclude_smiles: str | Path | Sequence[str] | set[str] | pd.Series | pd.DataFrame | None
        Optional SMILES list/set/Series/DataFrame/file of extra compounds (e.g. weak binders) to exclude.
    :param diversity_cutoff: float | None
        Tanimoto similarity cutoff for Butina decoy-decoy diversity clustering (default 0.6);
        pass None to skip clustering.
    :param pool: _DecoyPool | str | Path | Sequence[str] | set[str] | pd.Series | pd.DataFrame | None
        Optional pre-generated pool (.parquet path, _DecoyPool, DataFrame, or SMILES list/file);
        when None, samples candidate chunks live from model up to pool_size.
    :param save_pool: str | Path | None
        Optional .parquet path to persist the unfiltered base candidate pool for reuse across targets.
    :param pool_size: int
        Maximum number of live CLM molecules to sample when pool is None or top_up=True.
    :param top_up: bool
        When True and a cached pool is provided, sample extra live CLM chunks if base windows fall short.
    :param batch_size: int
        Parallel batch size for live CLM sampling.
    :param temp: float
        Sampling temperature for live CLM generation (>= 1.0 preserves property-tail diversity).
    :param max_widening_steps: int
        Maximum number of multiplicative window widening steps for under-filled actives.
    :param widening_rate: float
        Window widening multiplier per step (default 1.1).
    :param seed: int | None
        Optional integer seed for reproducible sampling and audit metrics.
    :param smiles_col: str
        Column name to read when inputs are DataFrames or CSV/TSV files.
    :param uncharge: bool
        Whether to neutralize ionizable groups during 2D standardization.
    :param num_threads: int
        Thread count for RDKit descriptor and fingerprint computation (0 = all hardware threads).
    :param output_dir: str | Path | None
        Optional directory to export Generated_decoys.csv, Decoys_analysis.csv, and Decoys_setting.csv.
    :param verbose: bool
        Print progress bars and final decoy audit summary.
    :param gpu: bool
        Use MLX GPU or PyTorch CUDA/MPS GPU for similarity matrix computation (and mlx-mol-cluster for
        clustering) when available; falls back cleanly to NumPy / RDKit CPU.
    :return: tuple[pd.DataFrame, DecoyReport]
        (decoys_df, report) where decoys_df holds the selected decoys and properties, and report
        holds per-active analysis, quality metrics, and run settings.
    """
    # Validate numeric/range arguments upfront
    if isinstance(n_decoys, bool) or not isinstance(n_decoys, int) or n_decoys < 0:
        raise ValueError(f"n_decoys must be an integer >= 0, got {n_decoys!r}")
    if (
        isinstance(max_tanimoto, bool)
        or not isinstance(max_tanimoto, (int, float))
        or not math.isfinite(max_tanimoto)
        or not (0.0 <= max_tanimoto <= 1.0)
    ):
        raise ValueError(f"max_tanimoto must be a finite float in [0.0, 1.0], got {max_tanimoto!r}")
    if diversity_cutoff is not None and (
        isinstance(diversity_cutoff, bool)
        or not isinstance(diversity_cutoff, (int, float))
        or not math.isfinite(diversity_cutoff)
        or not (0.0 <= diversity_cutoff <= 1.0)
    ):
        raise ValueError(f"diversity_cutoff must be None or a float in [0.0, 1.0], got {diversity_cutoff!r}")
    if isinstance(pool_size, bool) or not isinstance(pool_size, int) or pool_size <= 0:
        raise ValueError(f"pool_size must be a positive integer, got {pool_size!r}")
    if isinstance(max_widening_steps, bool) or not isinstance(max_widening_steps, int) or max_widening_steps < 0:
        raise ValueError(f"max_widening_steps must be an integer >= 0, got {max_widening_steps!r}")
    if (
        isinstance(widening_rate, bool)
        or not isinstance(widening_rate, (int, float))
        or not math.isfinite(widening_rate)
        or widening_rate <= 1.0
    ):
        raise ValueError(f"widening_rate must be a finite float > 1.0, got {widening_rate!r}")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise ValueError(f"seed must be an integer or None, got {seed!r}")

    resolved_props = _resolve_match_props(match_props, include_sa=include_sa)
    windows = _resolve_property_windows(resolved_props, property_windows=property_windows)
    need_sa = "SA_Score" in resolved_props
    needed_pool_props = ALL_DECOY_PROPS if need_sa else (*BASE_MATCH_PROPS, "TPSA", "RingCount")
    audit_seed = 42 if seed is None else int(seed)

    # Parse and standardize actives & optional exclusion SMILES
    prep_act = _load_actives(
        actives,
        smiles_col=smiles_col,
        fp_radius=fp_radius,
        fp_bits=fp_bits,
        include_sa=need_sa,
        uncharge=uncharge,
        num_threads=num_threads,
    )
    exclude_set = _parse_exclude_smiles(exclude_smiles, smiles_col=smiles_col, uncharge=uncharge)

    if pool is None and model is None:
        raise ValueError("Provide either a loaded MolBakery (`model`) or a pre-generated `pool`.")
    if top_up and model is None:
        raise ValueError("top_up=True requires a loaded MolBakery (`model`).")

    preferred_backend = backend
    if preferred_backend is None and model is not None:
        preferred_backend = getattr(model, "backend", None)
        if preferred_backend is None:
            req = getattr(model, "_requested_backend", None)
            if req in ("mlx", "torch"):
                preferred_backend = req
    pref_norm = preferred_backend.strip().lower() if isinstance(preferred_backend, str) else None

    effective_device = device
    if effective_device is None and model is not None:
        effective_device = getattr(model, "device", None)
    eff_gpu = bool(gpu) and (_normalize_device_hint(effective_device) != "cpu")

    # Seed active backend RNGs when live sampling may occur (skip unused backend imports)
    need_live = (pool is None) or bool(top_up)
    if need_live and seed is not None:
        if pref_norm != "torch":
            from molbakery.backends import try_import_mlx_core

            _mx = try_import_mlx_core()
            if _mx is not None:
                try:
                    _mx.random.seed(int(seed))
                except Exception:
                    pass
        if pref_norm != "mlx":
            try:
                import torch

                torch.manual_seed(int(seed))
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(int(seed))
            except ImportError:
                pass

    # Acquire candidate pool and exclude active-similar molecules (pool-first before widening)
    base_pools: list[_DecoyPool] = []
    filtered_chunks: list[_FilteredPool] = []
    seen_pool_smiles: set[str] = set()
    seen_surv_smiles: set[str] = set()
    chunk_include_sa = need_sa

    if pool is not None:
        loaded_pool = _normalize_pool_source(
            pool,
            smiles_col=smiles_col,
            fp_radius=fp_radius,
            fp_bits=fp_bits,
            include_sa=need_sa,
            uncharge=uncharge,
            num_threads=num_threads,
        )
        loaded_pool = _ensure_pool_features(
            loaded_pool,
            needed_props=needed_pool_props,
            fp_radius=fp_radius,
            fp_bits=fp_bits,
            uncharge=uncharge,
            num_threads=num_threads,
        )
        if top_up:
            pool_uncharge = loaded_pool.metadata.get("uncharge")
            if pool_uncharge is not None and bool(pool_uncharge) != bool(uncharge):
                raise ValueError(
                    f"Cannot combine top_up=True with a pool built under uncharge={bool(pool_uncharge)} "
                    f"while uncharge={bool(uncharge)} was requested; pass matching uncharge={bool(pool_uncharge)}."
                )
        chunk_include_sa = loaded_pool.has_sa
        if save_pool is not None:
            base_pools.append(loaded_pool)
        seen_pool_smiles.update(loaded_pool.smiles)
        init_filtered = _filter_pool_against_actives(
            loaded_pool,
            prep_act,
            max_tanimoto=max_tanimoto,
            exclude_scaffolds=exclude_scaffolds,
            exclude_smiles_set=exclude_set,
            gpu=eff_gpu,
            backend=preferred_backend,
            device=effective_device,
        )
        filtered_chunks.append(init_filtered)
        if len(init_filtered) > 0:
            seen_surv_smiles.update(init_filtered.df["smiles"].tolist())

    # Live sampling (either pool=None or cached pool with top_up=True); skip sampling if n_decoys == 0
    if n_decoys > 0 and ((pool is None) or (top_up and model is not None)):
        if model is None:
            raise ValueError("Live pool sampling requires a loaded MolBakery.")
        live_budget = int(pool_size)
        live_sampled = 0
        chunk_idx = 0
        n_actives = len(prep_act)
        covered = 0
        early_stopped = False
        # Pull reasonably sized chunks so pool-first stops early if base windows are already satisfied
        target_total_needed = n_actives * n_decoys
        chunk_target = min(live_budget, max(2_000, min(10_000, max(target_total_needed * 8, batch_size * 8))))

        t0_counts = np.zeros(n_actives, dtype=np.int64)
        t0_union = 0
        if filtered_chunks and len(filtered_chunks[0]) > 0:
            t0_counts, t0_union = _count_tier0_coverage(
                filtered_chunks[0].df, prep_act.df, resolved_props, windows
            )
            covered = int((t0_counts >= n_decoys).sum())
            if covered == n_actives and t0_union >= target_total_needed:
                early_stopped = True

        if not early_stopped:
            def _build_chunk_pool(chunk_smis: list[str], chunk_mols: list[Chem.Mol]) -> _DecoyPool:
                return _build_decoy_pool_from_mols(
                    chunk_smis,
                    chunk_mols,
                    fp_radius=fp_radius,
                    fp_bits=fp_bits,
                    include_sa=chunk_include_sa,
                    uncharge=uncharge,
                    temp=float(temp),
                    num_threads=num_threads,
                )

            def _commit_chunk_pool(chunk_pool: _DecoyPool, committed_idx: int) -> bool:
                nonlocal covered, t0_counts, t0_union
                if save_pool is not None:
                    base_pools.append(chunk_pool)
                chunk_filtered = _filter_pool_against_actives(
                    chunk_pool,
                    prep_act,
                    max_tanimoto=max_tanimoto,
                    exclude_scaffolds=exclude_scaffolds,
                    exclude_smiles_set=exclude_set,
                    gpu=eff_gpu,
                    backend=preferred_backend,
                    device=effective_device,
                )
                filtered_chunks.append(chunk_filtered)
                # Incrementally update tier-0 counts on only the new chunk's unseen survivors (O(K) total)
                if len(chunk_filtered) > 0:
                    chunk_smis = chunk_filtered.df["smiles"].tolist()
                    if seen_surv_smiles.isdisjoint(chunk_smis):
                        seen_surv_smiles.update(chunk_smis)
                        new_surv_df = chunk_filtered.df
                    else:
                        new_mask = [s not in seen_surv_smiles for s in chunk_smis]
                        seen_surv_smiles.update(s for s, keep in zip(chunk_smis, new_mask) if keep)
                        new_surv_df = chunk_filtered.df.loc[new_mask]
                    if len(new_surv_df) > 0:
                        c_counts, c_union = _count_tier0_coverage(
                            new_surv_df, prep_act.df, resolved_props, windows
                        )
                        t0_counts += c_counts
                        t0_union += c_union
                covered = int((t0_counts >= n_decoys).sum())
                pbar.set_postfix_str(f"Chunk={committed_idx}, Matched={covered}/{n_actives}")
                return bool(covered == n_actives and t0_union >= target_total_needed)

            pbar = tqdm(
                total=live_budget,
                desc=f"Generating Decoy Pool (max {live_budget:,})",
                disable=not verbose,
            )
            try:
                with ThreadPoolExecutor(max_workers=1) as executor:
                    pending_pool_future: Future[_DecoyPool] | None = None
                    pending_chunk_idx = 0
                    while live_sampled < live_budget:
                        chunk_idx += 1
                        pbar.set_postfix_str(f"Chunk={chunk_idx}, Matched={covered}/{n_actives}")
                        req = min(chunk_target, live_budget - live_sampled)
                        smis, mols, _ = model._sample_smiles_chunk(
                            n_mols=req,
                            batch_size=batch_size,
                            temp=temp,
                            seen_smiles=seen_pool_smiles,
                            uncharge=uncharge,
                            verbose=verbose,
                            pbar=pbar,
                        )

                        if pending_pool_future is not None:
                            prev_pool = pending_pool_future.result()
                            pending_pool_future = None
                            if _commit_chunk_pool(prev_pool, pending_chunk_idx):
                                early_stopped = True
                                if not smis:
                                    break

                        if not smis:
                            break
                        live_sampled += len(smis)

                        # Only overlap pure-CPU chunk featurization with the next GPU chunk when
                        # this chunk cannot possibly satisfy early stopping (zero wasted GPU chunks;
                        # GPU Tanimoto filtering always stays on the main thread).
                        cannot_early_stop = (
                            t0_union + len(smis) < target_total_needed
                            or int(t0_counts.min()) + len(smis) < n_decoys
                        )
                        if live_sampled < live_budget and cannot_early_stop:
                            pending_pool_future = executor.submit(_build_chunk_pool, smis, mols)
                            pending_chunk_idx = chunk_idx
                        else:
                            if _commit_chunk_pool(_build_chunk_pool(smis, mols), chunk_idx):
                                early_stopped = True
                                break

                    if pending_pool_future is not None:
                        if _commit_chunk_pool(pending_pool_future.result(), pending_chunk_idx):
                            early_stopped = True
            finally:
                pbar.close()

            if verbose:
                if early_stopped:
                    print(
                        f"Stopped early: base property windows satisfied for {covered}/{n_actives} "
                        f"active(s) after {live_sampled:,}/{live_budget:,} sampled."
                    )
                elif live_sampled >= live_budget:
                    print(
                        f"Reached pool_size={live_budget:,} ({covered}/{n_actives} active(s) met base "
                        f"property windows); proceeding to decoy selection and adaptive widening."
                    )
                elif live_sampled > 0:
                    print(
                        f"Live sampling stopped with no new unique molecules after "
                        f"{live_sampled:,}/{live_budget:,} sampled ({covered}/{n_actives} active(s) "
                        f"met base property windows)."
                    )

    # Concatenate all filtered chunks once after the live sampling loop exits
    filtered_pool = _concat_filtered_pools(filtered_chunks) if filtered_chunks else None
    if filtered_pool is None:
        empty_pool = _build_decoy_pool_from_mols(
            [], [], fp_radius=fp_radius, fp_bits=fp_bits, include_sa=need_sa, uncharge=uncharge
        )
        if save_pool is not None:
            base_pools.append(empty_pool)
        filtered_pool = _filter_pool_against_actives(
            empty_pool,
            prep_act,
            max_tanimoto=max_tanimoto,
            exclude_scaffolds=exclude_scaffolds,
            exclude_smiles_set=exclude_set,
            gpu=eff_gpu,
            backend=preferred_backend,
            device=effective_device,
        )

    if save_pool is not None and base_pools:
        non_empty_base = [p for p in base_pools if len(p) > 0]
        if len(non_empty_base) > 1:
            ref_cols = list(non_empty_base[0].df.columns)
            if any(list(p.df.columns) != ref_cols for p in non_empty_base[1:]):
                # Align to shared canonical base pool columns so extra cached metadata columns never break concat()
                shared_cols = [
                    c for c in ("smiles", "scaffold", *ALL_DECOY_PROPS)
                    if all(c in p.df.columns for p in non_empty_base)
                ]
                aligned_base = [
                    _DecoyPool(df=p.df[shared_cols].copy(), fps_packed=p.fps_packed, metadata=dict(p.metadata))
                    for p in non_empty_base
                ]
                full_base = _DecoyPool.concat(aligned_base)
            else:
                full_base = _DecoyPool.concat(non_empty_base)
        elif len(non_empty_base) == 1:
            full_base = non_empty_base[0]
        else:
            full_base = base_pools[0]
        saved_pool_path = _save_decoy_pool(full_base, save_pool)
        if verbose:
            print(f"Saved reusable base decoy pool ({len(full_base)} molecules) to {saved_pool_path}")

    # Pre-filter survivors to the exact union of per-active maximally widened property boxes before
    # Taylor-Butina clustering (mlx-mol-cluster, tiled PyTorch GPU, or tiled CPU), skipping unreachable candidates.
    cluster_ids: np.ndarray | None = None
    n_pool_clusters: int | None = None
    n_butina_candidates: int | None = None
    butina_backend: str | None = None
    if diversity_cutoff is not None:
        cluster_ids = np.full(len(filtered_pool), -1, dtype=np.int64)
        if n_decoys > 0 and len(filtered_pool) > 0:
            eligible_idx = _eligible_pool_indices_for_butina(
                filtered_pool.df,
                prep_act.df,
                resolved_props,
                windows,
                max_widening_steps=max_widening_steps,
                widening_rate=widening_rate,
            )
            n_butina_candidates = int(eligible_idx.size)
            if eligible_idx.size > 0:
                butina_backend = _resolve_butina_backend(
                    gpu=eff_gpu, preferred_backend=preferred_backend, device=effective_device
                )
                sub_fps = np.ascontiguousarray(filtered_pool.fps_packed[eligible_idx])
                clusters = _cluster_decoys_butina(
                    sub_fps,
                    similarity_cutoff=float(diversity_cutoff),
                    nbits=fp_bits,
                    gpu=eff_gpu,
                    backend=preferred_backend,
                    device=effective_device,
                )
                for cid, members in enumerate(clusters):
                    for m_idx in members:
                        cluster_ids[int(eligible_idx[m_idx])] = cid
                n_pool_clusters = len(clusters)
            else:
                n_pool_clusters = 0
        else:
            n_butina_candidates = 0
            n_pool_clusters = 0

    # Match physicochemical properties and perform scarcest-first global selection
    decoys_df, analysis_df, sel_meta = _select_property_matched_decoys(
        filtered_pool,
        prep_act,
        match_props=resolved_props,
        windows=windows,
        n_decoys=n_decoys,
        cluster_ids=cluster_ids,
        max_widening_steps=max_widening_steps,
        widening_rate=widening_rate,
    )

    # Compute FCFP4 on selected decoys only and run full quality audit
    fp_threads = None if num_threads <= 0 else num_threads
    if len(decoys_df) > 0:
        surv_indices = decoys_df.pop("_surv_idx").to_numpy(dtype=np.int64)
        selected_mols = [Chem.MolFromSmiles(s) for s in decoys_df["smiles"]]
        selected_ecfp_packed = np.ascontiguousarray(filtered_pool.fps_packed[surv_indices])
        selected_fcfp4_packed = _pack_fingerprints(
            _compute_morgan_fingerprints(selected_mols, radius=2, nbits=2048, use_features=True, num_threads=fp_threads)
        )
        max_fcfp4 = _compute_max_tanimoto_against_reference(
            selected_fcfp4_packed,
            prep_act.fcfp4_packed,
            nbits=2048,
            gpu=eff_gpu,
            backend=preferred_backend,
            device=effective_device,
        )
        decoys_df["MaxActiveFCFP4"] = max_fcfp4.astype(np.float64)
        max_ecfp = decoys_df["MaxActiveTanimoto"].to_numpy(dtype=np.float32)
    else:
        if "_surv_idx" in decoys_df.columns:
            decoys_df = decoys_df.drop(columns=["_surv_idx"])
        selected_mols = []
        selected_ecfp_packed = np.empty((0, (fp_bits + 7) // 8), dtype=np.uint8)
        selected_fcfp4_packed = np.empty((0, 256), dtype=np.uint8)
        max_ecfp = np.empty(0, dtype=np.float32)
        max_fcfp4 = np.empty(0, dtype=np.float32)

    metrics = _audit_decoys_impl(
        actives=None,
        decoys=decoys_df,
        match_props=resolved_props,
        include_sa=need_sa,
        fp_radius=fp_radius,
        fp_bits=fp_bits,
        smiles_col="smiles",
        uncharge=uncharge,
        seed=audit_seed,
        num_threads=num_threads,
        gpu=eff_gpu,
        backend=preferred_backend,
        device=effective_device,
        prepared_actives=prep_act,
        decoy_mols=selected_mols,
        decoy_fps_packed=selected_ecfp_packed,
        decoy_fcfp4_packed=selected_fcfp4_packed,
        max_active_ecfp=max_ecfp,
        max_active_fcfp4=max_fcfp4,
    )
    metrics["pool_total"] = filtered_pool.n_pool_total
    metrics["pool_after_exact_exclusion"] = filtered_pool.n_after_exact_excl
    metrics["pool_after_tanimoto"] = filtered_pool.n_after_tanimoto
    metrics["pool_survivors"] = filtered_pool.n_after_scaffold
    metrics["pool_butina_candidates"] = n_butina_candidates
    metrics["pool_total_clusters"] = n_pool_clusters
    metrics["butina_backend"] = butina_backend
    metrics["n_shortfall_actives"] = sel_meta["n_shortfall_actives"]
    metrics["n_cluster_cap_relaxed"] = sel_meta["n_cluster_cap_relaxed"]
    if sel_meta["ood_warnings"]:
        metrics["warnings"] = list(metrics["warnings"]) + list(sel_meta["ood_warnings"])

    settings = {
        "n_decoys": int(n_decoys),
        "max_tanimoto": float(max_tanimoto),
        "fp_radius": int(fp_radius),
        "fp_bits": int(fp_bits),
        "match_props": list(resolved_props),
        "property_windows": dict(windows),
        "exclude_scaffolds": bool(exclude_scaffolds),
        "diversity_cutoff": None if diversity_cutoff is None else float(diversity_cutoff),
        "butina_backend": butina_backend,
        "pool_size": int(pool_size),
        "top_up": bool(top_up),
        "temp": float(temp),
        "max_widening_steps": int(max_widening_steps),
        "widening_rate": float(widening_rate),
        "uncharge": bool(uncharge),
        "seed": seed,
    }
    report = DecoyReport(analysis=analysis_df, metrics=metrics, settings=settings)

    if output_dir is not None:
        _save_decoy_report(decoys_df, report, output_dir)
    if verbose:
        _print_decoy_summary(report)

    return decoys_df, report


def plot_decoy_audit(
    actives: SmilesInput,
    decoys: SmilesInput,
    *,
    inactives: SmilesInput | None = None,
    match_props: Sequence[str] | None = None,
    include_sa: bool = True,
    fp_radius: int = 2,
    fp_bits: int = 2048,
    structural_method: str = "tsne",
    smiles_col: str = "smiles",
    uncharge: bool = True,
    seed: int = 42,
    save_path: str | Path | None = None,
    figsize: tuple[float, float] = (12.0, 5.2),
):
    """
    Create a side-by-side 2-panel decoy quality audit figure showing physicochemical property space
    (2D PCA where actives and decoys should overlap) alongside structural fingerprint space (2D
    t-SNE or PCA where decoys should separate from active clusters). Safe under MPLBACKEND=Agg.
    :param actives: str | Path | Sequence[str] | set[str] | pd.Series | pd.DataFrame
        Active molecules as list/Series/DataFrame of SMILES or file path.
    :param decoys: str | Path | Sequence[str] | set[str] | pd.Series | pd.DataFrame
        Generated decoys as pd.DataFrame or sequence/file of SMILES.
    :param inactives: str | Path | Sequence[str] | set[str] | pd.Series | pd.DataFrame | None
        Optional confirmed inactives to overlay on both panels.
    :param match_props: Sequence[str] | None
        Property names projected in the physicochemical PCA panel; None uses defaults.
    :param include_sa: bool
        Whether to include SA_Score when match_props is None.
    :param fp_radius: int
        Morgan fingerprint radius for the structural panel (default 2).
    :param fp_bits: int
        Morgan fingerprint length in bits.
    :param structural_method: str
        Dimensionality reduction for the structural panel: "tsne" (default) or "pca".
    :param smiles_col: str
        SMILES column name when reading DataFrames or CSV/TSV files.
    :param uncharge: bool
        Whether to neutralize ionizable groups during 2D standardization.
    :param seed: int
        Random seed for PCA and t-SNE embeddings.
    :param save_path: str | Path | None
        Optional image path (e.g. .png) to save the figure at 150 DPI.
    :param figsize: tuple[float, float]
        Matplotlib figure size (width, height) in inches.
    :return: tuple[matplotlib.figure.Figure, np.ndarray]
        (fig, axes) for further customization or closing.
    """
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import StandardScaler

    if structural_method not in ("tsne", "pca"):
        raise ValueError(f"structural_method must be 'tsne' or 'pca', got {structural_method!r}")

    resolved_props = _resolve_match_props(match_props, include_sa=include_sa)

    def _featurize_group(source: SmilesInput, label: str) -> tuple[np.ndarray, np.ndarray]:
        raw = _extract_raw_smiles(source, smiles_col=smiles_col, param_name=label)
        _, _, mols, _, _ = _standardize_entries(raw, uncharge=uncharge, deduplicate=False)
        if not mols:
            raise ValueError(f"{label} contains no valid molecules to plot.")
        props = _compute_decoy_properties(mols, columns=resolved_props)[list(resolved_props)].to_numpy(dtype=np.float64)
        fps = _unpack_fingerprints(
            _pack_fingerprints(_compute_morgan_fingerprints(mols, radius=fp_radius, nbits=fp_bits)),
            nbits=fp_bits,
            dtype=np.float32,
        )
        return props, fps

    groups: list[tuple[str, np.ndarray, np.ndarray, str, str, float, int]] = []
    dec_props, dec_fps = _featurize_group(decoys, "decoys")
    groups.append(("Decoys", dec_props, dec_fps, "#4C78A8", "o", 0.45, 22))
    if inactives is not None:
        inact_props, inact_fps = _featurize_group(inactives, "inactives")
        groups.append(("Confirmed Inactives", inact_props, inact_fps, "#72B7B2", "s", 0.60, 28))
    act_props, act_fps = _featurize_group(actives, "actives")
    groups.append(("Actives", act_props, act_fps, "#E45756", "^", 0.90, 48))

    all_props = np.vstack([g[1] for g in groups])
    all_fps = np.vstack([g[2] for g in groups])
    counts = [len(g[1]) for g in groups]
    n_total = len(all_props)

    # Left panel: 2D PCA on standardized physicochemical descriptors (guard constant / zero-variance inputs)
    X_prop_scaled = StandardScaler().fit_transform(all_props)
    if float(np.ptp(X_prop_scaled)) <= 0.0:
        prop_2d = np.zeros((n_total, 2), dtype=np.float64)
        var_str = "constant"
    else:
        n_comp_prop = min(2, X_prop_scaled.shape[0], X_prop_scaled.shape[1])
        pca_prop = PCA(n_components=n_comp_prop, random_state=seed)
        prop_2d = pca_prop.fit_transform(X_prop_scaled)
        ratios = np.nan_to_num(pca_prop.explained_variance_ratio_, nan=0.0)
        if prop_2d.shape[1] == 1:
            prop_2d = np.column_stack([prop_2d, np.zeros(n_total)])
            var_str = f"PC1 {ratios[0] * 100:.1f}%"
        else:
            var_str = f"PC1 {ratios[0] * 100:.1f}%, PC2 {ratios[1] * 100:.1f}%"

    # Right panel: 2D t-SNE (with PCA pre-reduction if large) or PCA on Morgan fingerprints
    # Guard degenerate/identical fingerprints so TSNE(init="pca") never hits zero-variance BH segfault
    n_unique_fps = int(np.unique(all_fps, axis=0).shape[0])
    if float(np.ptp(all_fps)) <= 0.0 or n_unique_fps < 2:
        struct_2d = np.zeros((n_total, 2), dtype=np.float64)
        struct_title = f"Structural Space (Morgan r={fp_radius} constant)"
        sx_label, sy_label = "PC1", "PC2"
    elif structural_method == "tsne" and n_total >= 5 and n_unique_fps >= 3:
        pca_dim = min(50, n_total - 1, all_fps.shape[1])
        fp_pre = PCA(n_components=pca_dim, random_state=seed).fit_transform(all_fps) if pca_dim >= 2 else all_fps
        if float(np.ptp(fp_pre)) <= 0.0:
            struct_2d = np.zeros((n_total, 2), dtype=np.float64)
            struct_title = f"Structural Space (Morgan r={fp_radius} PCA)"
            sx_label, sy_label = "PC1", "PC2"
        else:
            perplexity = min(30.0, max(2.0, (n_total - 1) / 3.0))
            struct_2d = TSNE(n_components=2, perplexity=perplexity, init="pca", random_state=seed).fit_transform(fp_pre)
            struct_title = f"Structural Space (Morgan r={fp_radius} t-SNE)"
            sx_label, sy_label = "t-SNE 1", "t-SNE 2"
    else:
        n_comp_fp = min(2, n_total, all_fps.shape[1])
        pca_fp = PCA(n_components=n_comp_fp, random_state=seed)
        struct_2d = pca_fp.fit_transform(all_fps)
        if struct_2d.shape[1] == 1:
            struct_2d = np.column_stack([struct_2d, np.zeros(n_total)])
        struct_title = f"Structural Space (Morgan r={fp_radius} PCA)"
        sx_label, sy_label = "PC1", "PC2"

    fig, axes = plt.subplots(1, 2, figsize=figsize)
    offset = 0
    for (name, _, _, color, marker, alpha, size), cnt in zip(groups, counts):
        sl = slice(offset, offset + cnt)
        offset += cnt
        axes[0].scatter(prop_2d[sl, 0], prop_2d[sl, 1], c=color, marker=marker, alpha=alpha, s=size, label=f"{name} ({cnt})")
        axes[1].scatter(struct_2d[sl, 0], struct_2d[sl, 1], c=color, marker=marker, alpha=alpha, s=size, label=f"{name} ({cnt})")

    axes[0].set_title(f"Physicochemical Space PCA ({var_str})")
    axes[0].set_xlabel("PC1")
    axes[0].set_ylabel("PC2")
    axes[0].legend(frameon=False)

    axes[1].set_title(struct_title)
    axes[1].set_xlabel(sx_label)
    axes[1].set_ylabel(sy_label)
    axes[1].legend(frameon=False)

    fig.tight_layout()
    if save_path is not None:
        dest = Path(save_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(dest, dpi=150, bbox_inches="tight")
    return fig, axes
