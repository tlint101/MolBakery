"""Property window resolution, tier-0 coverage, Butina pre-filtering, and scarcest-first decoy selection."""

from __future__ import annotations

import math
import warnings
from typing import Any, Sequence

import numpy as np
import pandas as pd

from .pool import _FilteredPool, _PreparedActives
from .properties import (
    ALL_DECOY_PROPS,
    BASE_MATCH_PROPS,
    DEFAULT_MATCH_PROPS,
    DEFAULT_PROPERTY_WINDOWS,
    _OUTPUT_DESCRIPTOR_ORDER,
    sascorer,
)


def _resolve_match_props(
    match_props: Sequence[str] | None = None,
    *,
    include_sa: bool = True,
) -> tuple[str, ...]:
    """
    Validate and resolve the physicochemical property names used for decoy matching.
    Defaults to the 7-property set (MW, LogP, RotatableBonds, HBA, HBD, FormalCharge, SA_Score)
    when include_sa=True, or the 6 base properties without SA_Score when include_sa=False.
    :param match_props: Sequence[str] | None
        Custom sequence of property names from ALL_DECOY_PROPS, or None to use defaults.
    :param include_sa: bool
        Whether to include SA_Score when match_props is None.
    :return: tuple[str, ...]
        Deduplicated tuple of validated descriptor column names.
    """
    if match_props is None:
        resolved = DEFAULT_MATCH_PROPS if include_sa else BASE_MATCH_PROPS
    else:
        if isinstance(match_props, str):
            raise TypeError(
                f"match_props must be a sequence of property names (e.g. ['MW', 'LogP', ...]) or None, "
                f"got str {match_props!r}. Supported properties: {ALL_DECOY_PROPS}"
            )
        resolved = tuple(dict.fromkeys(match_props))
        if not resolved:
            raise ValueError(f"match_props must contain at least one property from {ALL_DECOY_PROPS}.")
        unknown = [p for p in resolved if p not in ALL_DECOY_PROPS]
        if unknown:
            raise ValueError(f"Unknown match_props {unknown}; choose from {ALL_DECOY_PROPS}.")

    if "SA_Score" in resolved and sascorer is None:
        raise RuntimeError(
            "SA_Score was requested in match_props, but RDKit Contrib.SA_Score.sascorer is unavailable. "
            "Pass include_sa=False or omit 'SA_Score' from match_props."
        )
    return resolved


def _resolve_property_windows(
    match_props: Sequence[str],
    property_windows: dict[str, float] | None = None,
) -> dict[str, float]:
    """
    Merge optional per-property half-window overrides onto DEFAULT_PROPERTY_WINDOWS.
    :param match_props: Sequence[str]
        Validated property names being matched.
    :param property_windows: dict[str, float] | None
        Optional mapping of property name to positive base half-window override.
    :return: dict[str, float]
        Mapping from each matched property name to its base half-window width.
    """
    windows = {p: float(DEFAULT_PROPERTY_WINDOWS[p]) for p in match_props}
    if property_windows is not None:
        for prop, val in property_windows.items():
            if prop not in ALL_DECOY_PROPS:
                raise ValueError(f"Unknown property in property_windows: {prop!r}. Choose from {ALL_DECOY_PROPS}.")
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val <= 0:
                raise ValueError(f"Window for {prop!r} must be a positive finite number, got {val!r}.")
            if prop in windows:
                windows[prop] = float(val)
    return windows


def _tier_mask(
    abs_diff: np.ndarray,
    w_vec: np.ndarray,
    *,
    factor: float,
    charge_col_idx: int | None,
    charge_tol: float,
) -> np.ndarray:
    """
    Build a boolean mask of pool survivors falling inside property half-windows at one widening tier.
    :param abs_diff: np.ndarray
        Absolute property differences of shape (N_surv, P) relative to one active.
    :param w_vec: np.ndarray
        Base half-window widths of shape (P,).
    :param factor: float
        Multiplicative widening factor applied to non-charge properties.
    :param charge_col_idx: int | None
        Column index of FormalCharge in match_props, or None if not matched.
    :param charge_tol: float
        Allowed absolute difference in FormalCharge (0.0 for exact, 1.0 when relaxed).
    :return: np.ndarray
        Boolean array of length N_surv.
    """
    limits = w_vec * factor
    if charge_col_idx is not None:
        limits = limits.copy()
        limits[charge_col_idx] = charge_tol
    return np.all(abs_diff <= (limits + 1e-9), axis=1)


def _count_tier0_coverage(
    surv_df: pd.DataFrame,
    active_df: pd.DataFrame,
    match_props: Sequence[str],
    windows: dict[str, float],
) -> tuple[np.ndarray, int]:
    """
    Count base-window (1.0x, exact FormalCharge) candidate matches per active and across their union.
    :param surv_df: pd.DataFrame
        Surviving pool candidate descriptors.
    :param active_df: pd.DataFrame
        Active molecule descriptors.
    :param match_props: Sequence[str]
        Property names being matched.
    :param windows: dict[str, float]
        Base half-window widths per property.
    :return: tuple[np.ndarray, int]
        (per_active_match_counts, union_candidate_count).
    """
    n_act = len(active_df)
    if len(surv_df) == 0:
        return np.zeros(n_act, dtype=np.int64), 0

    X_pool = surv_df[list(match_props)].to_numpy(dtype=np.float64)
    X_act = active_df[list(match_props)].to_numpy(dtype=np.float64)
    w_vec = np.asarray([windows[p] for p in match_props], dtype=np.float64)
    charge_idx = match_props.index("FormalCharge") if "FormalCharge" in match_props else None

    counts = np.empty(n_act, dtype=np.int64)
    union_mask = np.zeros(len(surv_df), dtype=bool)
    for i in range(n_act):
        diff = np.abs(X_pool - X_act[i])
        m = _tier_mask(diff, w_vec, factor=1.0, charge_col_idx=charge_idx, charge_tol=0.0)
        counts[i] = int(m.sum())
        union_mask |= m
    return counts, int(union_mask.sum())


def _eligible_pool_indices_for_butina(
    surv_df: pd.DataFrame,
    active_df: pd.DataFrame,
    match_props: Sequence[str],
    windows: dict[str, float],
    *,
    max_widening_steps: int,
    widening_rate: float,
) -> np.ndarray:
    """
    Support function. Return sorted indices of Stage-1 surviving candidates inside the exact union of every active's
    maximally widened property box (including FormalCharge relaxation). Candidates outside this
    union can never be selected by _select_property_matched_decoys(), so excluding them before
    Taylor-Butina clustering avoids clustering unreachable molecules.
    :param surv_df: pd.DataFrame
        Surviving pool candidate descriptors.
    :param active_df: pd.DataFrame
        Active molecule descriptors.
    :param match_props: Sequence[str]
        Property names being matched.
    :param windows: dict[str, float]
        Base half-window widths per property.
    :param max_widening_steps: int
        Maximum multiplicative widening steps allowed in selection.
    :param widening_rate: float
        Multiplicative widening factor per step.
    :return: np.ndarray
        Sorted int64 indices into surv_df.
    """
    n_surv = len(surv_df)
    n_act = len(active_df)
    if n_surv == 0 or n_act == 0:
        return np.empty(0, dtype=np.int64)

    X_pool = surv_df[list(match_props)].to_numpy(dtype=np.float64)
    X_act = active_df[list(match_props)].to_numpy(dtype=np.float64)
    finite_act = np.all(np.isfinite(X_act), axis=1)
    if not np.any(finite_act):
        return np.empty(0, dtype=np.int64)
    X_act = X_act[finite_act]

    w_vec = np.asarray([windows[p] for p in match_props], dtype=np.float64)
    charge_idx = match_props.index("FormalCharge") if "FormalCharge" in match_props else None
    max_factor = float(widening_rate**max_widening_steps) if max_widening_steps > 0 else 1.0
    max_limits = w_vec * max_factor
    if charge_idx is not None:
        charge_max_tol = float(windows["FormalCharge"])
        max_limits[charge_idx] = charge_max_tol if charge_max_tol >= 1.0 - 1e-9 else 0.0
    tol = max_limits + 1e-9

    # Stage A: fast global hyperrectangle pre-filter to discard obvious outliers in O(N * P)
    lo = X_act.min(axis=0) - tol
    hi = X_act.max(axis=0) + tol
    global_idx = np.flatnonzero(np.all((X_pool >= lo) & (X_pool <= hi), axis=1))
    if global_idx.size == 0:
        return global_idx

    # Stage B: exact union of per-active maximally widened boxes inside global_idx
    Xg = X_pool[global_idx]
    span = np.maximum(np.nanmax(Xg, axis=0) - np.nanmin(Xg, axis=0), 1e-9)
    prune_col = int(np.argmin(tol / span))
    prune_vals = Xg[:, prune_col]
    prune_tol = float(tol[prune_col])

    in_union = np.zeros(global_idx.size, dtype=bool)
    for i in range(X_act.shape[0]):
        rem = np.flatnonzero(~in_union)
        if rem.size == 0:
            break
        act_row = X_act[i]
        # Narrow on the highest-selectivity column first to avoid copying all P columns per active
        narrow = rem[np.abs(prune_vals[rem] - act_row[prune_col]) <= prune_tol]
        if narrow.size == 0:
            continue
        hit = np.all(np.abs(Xg[narrow] - act_row) <= tol, axis=1)
        if np.any(hit):
            in_union[narrow[hit]] = True

    return global_idx[in_union]


def _build_empty_decoys_df(
    desc_cols: Sequence[str],
    *,
    has_clusters: bool,
) -> pd.DataFrame:
    """
    Create a schema-preserving empty decoy DataFrame when no decoys are selected.
    :param desc_cols: Sequence[str]
        Descriptor columns to include in the schema.
    :param has_clusters: bool
        Whether cluster_id should be included as the final column.
    :return: pd.DataFrame
        Empty DataFrame with the standard decoy output columns.
    """
    cols = [
        "smiles",
        "query_idx",
        "query_smiles",
        *desc_cols,
        "MaxActiveTanimoto",
        "MaxActiveFCFP4",
        "property_distance",
        "widening_factor",
        "scaffold",
    ]
    if has_clusters:
        cols.append("cluster_id")
    return pd.DataFrame(columns=cols)


def _select_property_matched_decoys(
    filtered_pool: _FilteredPool,
    prepared_actives: _PreparedActives,
    *,
    match_props: Sequence[str],
    windows: dict[str, float],
    n_decoys: int,
    cluster_ids: np.ndarray | None,
    max_widening_steps: int = 10,
    widening_rate: float = 1.1,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """
    Match surviving candidates to each active using exact-charge-first relaxation, gentle adaptive
    widening (only for under-filled actives), scarcest-first ordering, cluster-aware diversity
    capping, and global one-decoy-one-owner assignment.
    :param filtered_pool: _FilteredPool
        Candidates that passed similarity and scaffold exclusion against all actives.
    :param prepared_actives: _PreparedActives
        Standardized active set.
    :param match_props: Sequence[str]
        Descriptor names used for window filtering and normalized distance ranking.
    :param windows: dict[str, float]
        Base half-window widths per matched property.
    :param n_decoys: int
        Target number of unique decoys to assign per active.
    :param cluster_ids: np.ndarray | None
        Optional Butina cluster ID per surviving candidate (None disables cluster capping).
    :param max_widening_steps: int
        Maximum number of multiplicative widening steps for under-filled actives.
    :param widening_rate: float
        Per-step window multiplier (default 1.1).
    :return: tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]
        (decoys_df, per_active_analysis_df, selection_summary_dict).
    """
    active_df = prepared_actives.df
    n_act = len(active_df)
    n_surv = len(filtered_pool)
    has_clusters = cluster_ids is not None

    desc_cols = [c for c in _OUTPUT_DESCRIPTOR_ORDER if c in filtered_pool.df.columns]
    for p in match_props:
        if p in filtered_pool.df.columns and p not in desc_cols:
            desc_cols.append(p)

    if n_surv == 0 or n_decoys == 0:
        analysis_rows = [
            {
                "query_idx": int(active_df.loc[i, "query_idx"]),
                "query_smiles": str(active_df.loc[i, "smiles"]),
                "pool_total": filtered_pool.n_pool_total,
                "after_tanimoto_scaffold": 0,
                "tier0_matches": 0,
                "final_window_matches": 0,
                "assigned": 0,
                "widening_factor": 1.0,
                "charge_relaxed": False,
                "cluster_cap_relaxed": False,
                "shortfall": n_decoys > 0,
            }
            for i in range(n_act)
        ]
        return (
            _build_empty_decoys_df(desc_cols, has_clusters=has_clusters),
            pd.DataFrame(analysis_rows),
            {"n_shortfall_actives": n_act if n_decoys > 0 else 0, "n_cluster_cap_relaxed": 0, "ood_warnings": []},
        )

    X_pool = filtered_pool.df[list(match_props)].to_numpy(dtype=np.float64)
    X_act = active_df[list(match_props)].to_numpy(dtype=np.float64)
    w_vec = np.asarray([windows[p] for p in match_props], dtype=np.float64)
    charge_idx = match_props.index("FormalCharge") if "FormalCharge" in match_props else None

    # Ordered widening schedule:
    #   1) Base 1.0x with exact FormalCharge (+/- 0)
    #   2) Base 1.0x with FormalCharge relaxed to windows["FormalCharge"] (if > 0)
    #   3) Gentle widening widening_rate^1 .. widening_rate^max_widening_steps (charge capped at charge_max_tol)
    charge_max_tol = float(windows["FormalCharge"]) if charge_idx is not None else 0.0
    tiers: list[tuple[float, float]] = [(1.0, 0.0)]
    if charge_idx is not None and charge_max_tol >= 1.0 - 1e-9:
        tiers.append((1.0, charge_max_tol))
    for step in range(1, max_widening_steps + 1):
        tiers.append((float(widening_rate**step), charge_max_tol))

    # Precompute base-window survivor counts to order actives scarcest-first
    tier0_counts = np.empty(n_act, dtype=np.int64)
    for i in range(n_act):
        diff = np.abs(X_pool - X_act[i])
        tier0_counts[i] = int(_tier_mask(diff, w_vec, factor=1.0, charge_col_idx=charge_idx, charge_tol=0.0).sum())

    pick_order = sorted(range(n_act), key=lambda i: (int(tier0_counts[i]), i))

    used_decoys: set[int] = set()
    used_clusters: set[int] = set()
    selected_records: list[dict[str, Any]] = []
    analysis_by_active: dict[int, dict[str, Any]] = {}

    for act_i in pick_order:
        diff = np.abs(X_pool - X_act[act_i])
        dists = np.sqrt(np.mean((diff / w_vec) ** 2, axis=1))

        picked: list[tuple[int, float, float]] = []  # (surv_idx, dist, widening_factor)
        picked_set: set[int] = set()
        used_factor_raw = 1.0
        cluster_cap_relaxed = False
        final_window_matches = int(tier0_counts[act_i])

        # Track outer-ring candidates per tier so each widening step only sorts newly admitted
        # candidates (and Pass 2 reuses Pass 1's sorted rings without re-masking or re-sorting).
        seen_in_prev_tiers = np.zeros(n_surv, dtype=bool)
        tier_rings: list[np.ndarray] = []

        def _get_tier_ring(tier_idx: int, factor: float, c_tol: float) -> np.ndarray:
            if tier_idx < len(tier_rings):
                return tier_rings[tier_idx]
            mask = _tier_mask(diff, w_vec, factor=factor, charge_col_idx=charge_idx, charge_tol=c_tol)
            cand_indices = np.flatnonzero(mask & ~seen_in_prev_tiers)
            if cand_indices.size > 0:
                seen_in_prev_tiers[cand_indices] = True
                if cand_indices.size > 1:
                    cand_indices = cand_indices[np.lexsort((cand_indices, dists[cand_indices]))]
            tier_rings.append(cand_indices)
            return cand_indices

        def _scan_tiers(*, enforce_cluster_cap: bool) -> None:
            nonlocal used_factor_raw
            for tier_idx, (factor, c_tol) in enumerate(tiers):
                if len(picked) >= n_decoys:
                    break
                sorted_cands = _get_tier_ring(tier_idx, factor, c_tol)
                if sorted_cands.size == 0:
                    continue

                took_any_at_tier = False
                for cand_idx in sorted_cands.tolist():
                    if cand_idx in used_decoys or cand_idx in picked_set:
                        continue
                    if enforce_cluster_cap and cluster_ids is not None:
                        cid = int(cluster_ids[cand_idx])
                        if cid in used_clusters:
                            continue
                        used_clusters.add(cid)
                    used_decoys.add(cand_idx)
                    picked_set.add(cand_idx)
                    picked.append((cand_idx, float(dists[cand_idx]), round(float(factor), 4)))
                    took_any_at_tier = True
                    if len(picked) >= n_decoys:
                        break
                if took_any_at_tier:
                    used_factor_raw = max(used_factor_raw, float(factor))

        # Pass 1: respect Butina cluster cap (<= 1 decoy per cluster globally)
        _scan_tiers(enforce_cluster_cap=has_clusters)

        # Pass 2 (shortfall fallback only): relax cluster cap while preserving one-decoy-one-owner
        if has_clusters and len(picked) < n_decoys:
            before_relax = len(picked)
            _scan_tiers(enforce_cluster_cap=False)
            if len(picked) > before_relax:
                cluster_cap_relaxed = True

        # Ground-truth charge_relaxed: True only if at least one selected decoy differed in FormalCharge
        if charge_idx is not None and picked:
            active_q = X_act[act_i, charge_idx]
            charge_relaxed = any(abs(X_pool[s_idx, charge_idx] - active_q) > 1e-9 for s_idx, _, _ in picked)
        else:
            charge_relaxed = False

        # Count total pool candidates inside the active's true unrounded final window
        # (round only for reporting so final_window_matches >= assigned always holds).
        final_c_tol = charge_max_tol if charge_relaxed else 0.0
        final_window_matches = int(
            _tier_mask(diff, w_vec, factor=used_factor_raw, charge_col_idx=charge_idx, charge_tol=final_c_tol).sum()
        )
        used_factor = round(used_factor_raw, 4)

        q_idx = int(active_df.loc[act_i, "query_idx"])
        q_smi = str(active_df.loc[act_i, "smiles"])
        for surv_idx, dist_val, wf in picked:
            rec: dict[str, Any] = {
                "_surv_idx": surv_idx,
                "smiles": str(filtered_pool.df.at[surv_idx, "smiles"]),
                "query_idx": q_idx,
                "query_smiles": q_smi,
            }
            for col in desc_cols:
                rec[col] = filtered_pool.df.at[surv_idx, col]
            rec["MaxActiveTanimoto"] = float(filtered_pool.max_tanimoto[surv_idx])
            rec["MaxActiveFCFP4"] = np.nan  # populated during quality audit
            rec["property_distance"] = dist_val
            rec["widening_factor"] = wf
            rec["scaffold"] = str(filtered_pool.df.at[surv_idx, "scaffold"])
            if has_clusters and cluster_ids is not None:
                rec["cluster_id"] = int(cluster_ids[surv_idx])
            selected_records.append(rec)

        analysis_by_active[act_i] = {
            "query_idx": q_idx,
            "query_smiles": q_smi,
            "pool_total": filtered_pool.n_pool_total,
            "after_tanimoto_scaffold": n_surv,
            "tier0_matches": int(tier0_counts[act_i]),
            "final_window_matches": final_window_matches,
            "assigned": len(picked),
            "widening_factor": used_factor,
            "charge_relaxed": charge_relaxed,
            "cluster_cap_relaxed": cluster_cap_relaxed,
            "shortfall": len(picked) < n_decoys,
        }

    # Reorder output cleanly by original active order (query_idx, then property_distance)
    analysis_df = pd.DataFrame([analysis_by_active[i] for i in range(n_act)])
    if selected_records:
        decoys_df = pd.DataFrame(selected_records)
        decoys_df = decoys_df.sort_values(
            by=["query_idx", "property_distance", "_surv_idx"], kind="mergesort"
        ).reset_index(drop=True)
    else:
        decoys_df = _build_empty_decoys_df(desc_cols, has_clusters=has_clusters)

    # Out-of-distribution check on under-filled or heavily widened actives
    ood_warnings: list[str] = []
    pool_mins = X_pool.min(axis=0)
    pool_maxs = X_pool.max(axis=0)
    for i in range(n_act):
        row = analysis_by_active[i]
        if row["shortfall"] or row["widening_factor"] > 1.5:
            oob_props = []
            for p_idx, prop in enumerate(match_props):
                val = X_act[i, p_idx]
                if val < pool_mins[p_idx] or val > pool_maxs[p_idx]:
                    oob_props.append(f"{prop}={val:.2f} (pool [{pool_mins[p_idx]:.2f}, {pool_maxs[p_idx]:.2f}])")
            if oob_props:
                ood_warnings.append(
                    f"Active query_idx={row['query_idx']} lies outside pool property range on: {', '.join(oob_props)}"
                )

    n_shortfall = int(analysis_df["shortfall"].sum())
    n_relaxed = int(analysis_df["cluster_cap_relaxed"].sum())
    if ood_warnings:
        warnings.warn(
            f"{len(ood_warnings)} active(s) lie outside the pool's property distribution "
            f"(e.g. {ood_warnings[0]}). Consider a larger pool or checking if actives are outside ZINC-22 space.",
            UserWarning,
            stacklevel=2,
        )

    sel_meta = {
        "n_shortfall_actives": n_shortfall,
        "n_cluster_cap_relaxed": n_relaxed,
        "ood_warnings": ood_warnings,
    }
    return decoys_df, analysis_df, sel_meta
