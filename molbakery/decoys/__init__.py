"""Property-matched 2D decoy generation subpackage for MolBakery.char()."""

from __future__ import annotations

from .audit import (
    DecoyReport,
    _audit_decoys_impl,
    _compute_doe_score,
    _compute_internal_decoy_diversity,
    _generate_decoys,
    audit_decoys,
    plot_decoy_audit,
)
from .butina import (
    _build_symmetric_csr,
    _butina_from_csr,
    _cluster_butina_cpu,
    _cluster_decoys_butina,
)
from .pool import (
    _DecoyPool,
    _FilteredPool,
    _PreparedActives,
    _build_decoy_pool_from_mols,
    _ensure_pool_features,
    _load_actives,
    _load_decoy_pool,
    _normalize_pool_source,
    _read_smiles_file,
    _save_decoy_pool,
)
from .properties import (
    ALL_DECOY_PROPS,
    BASE_MATCH_PROPS,
    DEFAULT_MATCH_PROPS,
    DEFAULT_PROPERTY_WINDOWS,
    _compute_decoy_properties,
    _compute_morgan_fingerprints,
    _compute_murcko_scaffolds,
    _pack_fingerprints,
    _standardize_entries,
    _standardize_mol_2d,
    _unpack_fingerprints,
)
from .selection import (
    _resolve_match_props,
    _select_property_matched_decoys,
)

__all__ = [
    "DecoyReport",
    "audit_decoys",
    "plot_decoy_audit",
    "BASE_MATCH_PROPS",
    "DEFAULT_MATCH_PROPS",
    "ALL_DECOY_PROPS",
    "DEFAULT_PROPERTY_WINDOWS",
]
