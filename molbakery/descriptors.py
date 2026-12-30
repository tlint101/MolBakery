import csv
import math
import re
from functools import lru_cache
from pathlib import Path
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, QED, rdMolDescriptors
from rdkit.Chem.FilterCatalog import (FilterCatalog, FilterCatalogEntry, FilterCatalogParams,
                                      SmartsMatcher)

try:
    from rdkit.Contrib.SA_Score import sascorer  # type: ignore
except ImportError:
    sascorer = None

DESCRIPTOR_COLUMNS = (
    "MW",
    "LogP",
    "SA_Score",
    "QED",
    "HBD",
    "HBA",
    "Fsp3",
    "RotatableBonds",
    "RingCount",
    "TPSA",
    "RadicalElectrons",
    "FormalCharge",
)

# Maps rule-set descriptor names to their fast unrounded RDKit calculators
_RULE_DESCRIPTOR_FNS = {
    "MW": Descriptors.MolWt,
    "LogP": Descriptors.MolLogP,
    "HBD": Lipinski.NumHDonors,
    "HBA": Lipinski.NumHAcceptors,
    "RotatableBonds": Lipinski.NumRotatableBonds,
    "TPSA": Descriptors.TPSA,
    "FormalCharge": Chem.GetFormalCharge,
}

# Detects explicit hydrogen atom queries (#1, [H], [1H], [2H], [3H]) anywhere in a SMARTS (incl. recursive $(...))
_EXPLICIT_H_SMARTS_RE = re.compile(r"#1(?!\d)|\[[123]?H\]")


def _compute_rule_descriptors(m, needed_keys, cache=None):
    """Compute only the unrounded descriptors required by active RULE_SETS, updating cache if given."""
    out = {} if cache is None else cache
    for key in needed_keys:
        if key not in out:
            out[key] = _RULE_DESCRIPTOR_FNS[key](m)
    return out


# Verified exact numerical parity (0.0 diff) against single-mol RDKit getters in calculate_descriptors()
_BATCH_PROP_SPEC: tuple[tuple[str, str], ...] = (
    ("MW", "amw"),
    ("LogP", "CrippenClogP"),
    ("HBD", "NumHBD"),
    ("HBA", "NumHBA"),
    ("Fsp3", "FractionCSP3"),
    ("RotatableBonds", "NumRotatableBonds"),
    ("RingCount", "NumRings"),
    ("TPSA", "tpsa"),
)


@lru_cache(maxsize=1)
def _batch_properties_calc() -> rdMolDescriptors.Properties:
    """Build and cache the RDKit Properties calculator for batch descriptor computation."""
    return rdMolDescriptors.Properties([rd_name for _, rd_name in _BATCH_PROP_SPEC])


@lru_cache(maxsize=1)
def _has_batch_rdkit_properties() -> bool:
    """Return True when RDKit supports multithreaded batch ComputeProperties(mols, numThreads=N)."""
    probe_mol = Chem.MolFromSmiles("C")
    try:
        res = _batch_properties_calc().ComputeProperties([probe_mol], numThreads=1)
        return len(res) == 1 and len(res[0]) == len(_BATCH_PROP_SPEC)
    except (TypeError, ValueError):
        return False


def calculate_descriptors(m, precomputed=None):
    """Compute the full descriptor dict for an RDKit Mol, reusing any already-computed raw values."""
    pre = precomputed or {}
    mw = pre["MW"] if "MW" in pre else Descriptors.MolWt(m)
    logp = pre["LogP"] if "LogP" in pre else Descriptors.MolLogP(m)
    hbd = pre["HBD"] if "HBD" in pre else Lipinski.NumHDonors(m)
    hba = pre["HBA"] if "HBA" in pre else Lipinski.NumHAcceptors(m)
    rotatable_bonds = pre["RotatableBonds"] if "RotatableBonds" in pre else Lipinski.NumRotatableBonds(m)
    tpsa = pre["TPSA"] if "TPSA" in pre else Descriptors.TPSA(m)
    formal_charge = pre["FormalCharge"] if "FormalCharge" in pre else Chem.GetFormalCharge(m)

    # features related to structure
    fsp3 = rdMolDescriptors.CalcFractionCSP3(m)
    rings = rdMolDescriptors.CalcNumRings(m)

    # sa score ranging from 1 (easy to make) and 10 (very difficult to make) :  J Cheminform 1, 8 (2009)
    sa_score = sascorer.calculateScore(m) if sascorer else "N/A"

    return {
        "MW": round(mw, 2),  # molecular weight
        "LogP": round(logp, 2),  # partition coeffecient
        "SA_Score": round(sa_score, 2) if isinstance(sa_score, float) else sa_score,
        "QED": round(QED.qed(m), 3),  # quantitative estimation of drug-likeness
        "HBD": hbd,  # hydrogen bond donors, RDKit definition
        "HBA": hba,  # hydrogen bond acceptors, RDKit definition
        "Fsp3": round(fsp3, 2),
        "RotatableBonds": rotatable_bonds,
        "RingCount": rings,
        "TPSA": round(tpsa, 2),
        "RadicalElectrons": Descriptors.NumRadicalElectrons(m),
        "FormalCharge": formal_charge,
    }


def calculate_descriptors_batch(mols, precomputed=None, *, num_threads: int = 0) -> list[dict]:
    """
    Compute full descriptor dicts for a sequence of RDKit Mols using RDKit's multithreaded C++
    Properties.ComputeProperties(mols, numThreads=N) when available, with exact numerical and
    type parity against calculate_descriptors().
    """
    mol_list = list(mols)
    if not mol_list:
        return []
    if precomputed is not None:
        pre_list = list(precomputed)
        if len(pre_list) != len(mol_list):
            raise ValueError(
                f"precomputed length ({len(pre_list)}) must match mols length ({len(mol_list)})"
            )
    else:
        pre_list = None

    if not _has_batch_rdkit_properties():
        if pre_list is None:
            return [calculate_descriptors(m) for m in mol_list]
        return [calculate_descriptors(m, precomputed=pre) for m, pre in zip(mol_list, pre_list)]

    mat = _batch_properties_calc().ComputeProperties(mol_list, numThreads=num_threads)
    results: list[dict] = []
    for i, m in enumerate(mol_list):
        pre = pre_list[i] if pre_list is not None and pre_list[i] else None
        row = mat[i]
        mw = pre["MW"] if (pre and "MW" in pre) else float(row[0])
        logp = pre["LogP"] if (pre and "LogP" in pre) else float(row[1])
        hbd = pre["HBD"] if (pre and "HBD" in pre) else int(round(row[2]))
        hba = pre["HBA"] if (pre and "HBA" in pre) else int(round(row[3]))
        fsp3 = float(row[4])
        rotatable_bonds = pre["RotatableBonds"] if (pre and "RotatableBonds" in pre) else int(round(row[5]))
        rings = int(round(row[6]))
        tpsa = pre["TPSA"] if (pre and "TPSA" in pre) else float(row[7])
        formal_charge = pre["FormalCharge"] if (pre and "FormalCharge" in pre) else Chem.GetFormalCharge(m)
        sa_score = sascorer.calculateScore(m) if sascorer else "N/A"
        results.append({
            "MW": round(mw, 2),
            "LogP": round(logp, 2),
            "SA_Score": round(sa_score, 2) if isinstance(sa_score, float) else sa_score,
            "QED": round(QED.qed(m), 3),
            "HBD": hbd,
            "HBA": hba,
            "Fsp3": round(fsp3, 2),
            "RotatableBonds": rotatable_bonds,
            "RingCount": rings,
            "TPSA": round(tpsa, 2),
            "RadicalElectrons": Descriptors.NumRadicalElectrons(m),
            "FormalCharge": formal_charge,
        })
    return results


# structural alerts from RDKIT
_CATALOG_NAMES = FilterCatalogParams.FilterCatalogs.names
_PAINS_SUBS = ("PAINS_A", "PAINS_B", "PAINS_C")
_CHEMBL_SUBS = (
    "CHEMBL_BMS", "CHEMBL_Dundee", "CHEMBL_Glaxo", "CHEMBL_Inpharmatica",
    "CHEMBL_LINT", "CHEMBL_MLSMR", "CHEMBL_SureChEMBL",
)
#   ALL                  1585   every catalog below at once
#   PAINS                 480   = PAINS_A + PAINS_B + PAINS_C
#     PAINS_A              16
#     PAINS_B              55
#     PAINS_C             409
#   CHEMBL                770   = the seven CHEMBL_* sets below
#     CHEMBL_BMS          180
#     CHEMBL_Dundee       105
#     CHEMBL_Glaxo         55
#     CHEMBL_Inpharmatica  91
#     CHEMBL_LINT          57
#     CHEMBL_MLSMR        116
#     CHEMBL_SureChEMBL   166
#   BRENK                 105
#   NIH                   180
#   ZINC                   50

# Property rule sets, the published thresholds. Read as
# Rule of 5, Veber, and Egan rules
RULE_SETS = {
    # Lipinski et al., Adv Drug Deliv Rev 23, 3 (1997)
    "Ro5": (1, {"MW": (None, 500), "LogP": (None, 5), "HBD": (None, 5), "HBA": (None, 10)}),
    # Veber et al., J Med Chem 45, 2615 (2002)
    "Veber": (0, {"RotatableBonds": (None, 10), "TPSA": (None, 140)}),
    # Egan et al., J Med Chem 43, 3867 (2000)
    "Egan": (0, {"LogP": (-1.0, 5.88), "TPSA": (None, 131.6)}),
}

# pull additional rules from the .csv file in filter_rules/
_RULES_DIR = Path(__file__).parent / "filter_rules"
_ALERTS_CSV = "common_alerts_collection.csv"
_CSV_SETS = {"Bredt": ("bredt.csv", None)}
_KEKULIZE_SETS = {"Bredt"}  # this filter requires kekulized molecules
NIBR_EXCLUDE_SEVERITY = 10  # NIBR scores molecules instead of pass/fail; 10 or more fails

# filtering criteria in common_alerts_collection.csv
for _name in ("Alarm-NMR", "AlphaScreen-Hitters", "Chelator", "DNABinder", "Electrophilic",
              "Frequent-Hitter", "GST-Hitters", "Genotoxic-Carcinogenicity", "HIS-Hitters",
              "LD50-Oral", "LuciferaseInhibitor", "Non-Genotoxic-Carcinogenicity",
              "Reactive-Unstable-Toxic", "Skin", "Toxicophore"):
    _CSV_SETS[_name] = (_ALERTS_CSV, _name)


class _SmartsCatalog:
    """
    Wrapper over two RDKit FilterCatalogs compiled from unmerged SMARTS query Mols:
    one evaluated on H-suppressed molecules, and one (for rules containing explicit H
    atom queries like [#1,#6] or [H]) evaluated on Chem.AddHs(m). Avoids RDKit's
    MergeQueryHs() warnings and silent false negatives on explicit-H-in-OR SMARTS.
    """

    def __init__(self, noh_catalog: FilterCatalog, h_catalog: FilterCatalog):
        self._noh = noh_catalog
        self._h = h_catalog

    @property
    def needs_explicit_h(self) -> bool:
        return self._h.GetNumEntries() > 0

    def GetNumEntries(self) -> int:
        return self._noh.GetNumEntries() + self._h.GetNumEntries()

    def HasMatch(self, mol, mol_with_h=None) -> bool:
        if self._noh.GetNumEntries() > 0 and self._noh.HasMatch(mol):
            return True
        if self._h.GetNumEntries() > 0:
            target_h = Chem.AddHs(mol) if mol_with_h is None else mol_with_h
            return self._h.HasMatch(target_h)
        return False

    def GetMatches(self, mol, mol_with_h=None) -> list:
        matches = list(self._noh.GetMatches(mol)) if self._noh.GetNumEntries() > 0 else []
        if self._h.GetNumEntries() > 0:
            target_h = Chem.AddHs(mol) if mol_with_h is None else mol_with_h
            matches.extend(self._h.GetMatches(target_h))
        return matches


def nibr_severity(m, mol_with_h=None):
    """
    Score a molecule against the NIBR alerts, on medchem's scale so the numbers are comparable.
    :param m:
        An RDKit molecule.
    :param mol_with_h:
        Optional precomputed Chem.AddHs(m) to avoid redundant hydrogen addition across alerts.
    :return: int
        NIBR_EXCLUDE_SEVERITY if any EXCLUDE rule matches, else the summed severity of the rules
        that did. Annotation rules score 0, so they are reported without ever causing a rejection.
    """
    catalog, severities = _nibr_catalog()
    hits = [severities[entry.GetDescription()] for entry in catalog.GetMatches(m, mol_with_h=mol_with_h)]
    if any(hit == 2 for hit in hits):
        return NIBR_EXCLUDE_SEVERITY
    return sum(hits)


@lru_cache(maxsize=None)
def _builtin_catalog(name: str) -> FilterCatalog:
    """Build and cache one built-in RDKit FilterCatalog once per process."""
    params = FilterCatalogParams()
    params.AddCatalog(_CATALOG_NAMES[name])
    return FilterCatalog(params)


def resolve_filters(names: str | list[str] | None):
    """
    Build filter objects to filter predicted molecules. Can handle a single or a list of filters.
    :param names: str | list[str] | None
        Alert catalog names from _CATALOG_NAMES, property rule sets from RULE_SETS, or a mix, e.g.
        "PAINS", "Ro5" or ["PAINS", "Ro5"]. None or empty disables filtering.
    :return: dict
        {name: FilterCatalog | _SmartsCatalog} for a catalog, and {name: None} for a rule set, which
        has nothing to build - passes_filters() reads its limits from RULE_SETS instead. In the order given.
    """
    if not names:
        return {}
    if isinstance(names, str):
        names = [names]

    resolved = {}
    for name in names:
        if name in RULE_SETS:
            resolved[name] = None
            continue
        if name in _CSV_SETS:
            resolved[name] = _csv_catalog(name)
            continue
        if name == "NIBR":
            raise ValueError("NIBR is scored rather than pass/fail, so it cannot gate generation. "
                             "Use descriptors.alert(df, filters='NIBR') instead: it adds NIBR and "
                             "NIBR_Severity columns and drops nothing.")
        if name not in _CATALOG_NAMES:
            raise ValueError(f"Unknown filter {name!r}. Rule sets: {', '.join(RULE_SETS)}. "
                             f"Catalogs: {', '.join(sorted(_CATALOG_NAMES))}. "
                             f"SMARTS sets: {', '.join(sorted(_CSV_SETS))}, NIBR.")
        resolved[name] = _builtin_catalog(name)
    return resolved


def passes_filters(m, resolved, desc_out=None):
    """
    Check a molecule against everything built by resolve_filters(), alerts and rule sets alike.
    :param m:
        An RDKit molecule.
    :param resolved: dict
        The output of resolve_filters().
    :param desc_out: dict | None
        Optional dict populated with any raw rule-set descriptors computed while checking RULE_SETS,
        so callers (e.g. MolBakery._row) can reuse them without recomputing.
    :return: tuple[bool, str | None]
        (True, None) when m passes everything, else (False, name of the first one that rejected it).
        Reporting which one failed is what makes the per-criterion breakdown possible.
    """
    descriptors = desc_out if desc_out is not None else {}
    kekulized, kekulized_done = None, False
    mol_with_h = None
    for name, catalog in resolved.items():
        # a None catalog marks a property rule set
        if catalog is None:
            _, limits = RULE_SETS[name]
            _compute_rule_descriptors(m, limits.keys(), cache=descriptors)
            if not passes_rule_set(descriptors, name):
                return False, name
            continue
        target = m
        if name in _KEKULIZE_SETS:
            if not kekulized_done:
                kekulized, kekulized_done = _kekulize(m), True
            # fail closed if a molecule cannot be kekulized for a kekulized-only alert (e.g. Bredt)
            if kekulized is None:
                return False, name
            target = kekulized
        # if molecule matches alert, it fails
        if isinstance(catalog, _SmartsCatalog):
            if catalog.needs_explicit_h and mol_with_h is None and target is m:
                mol_with_h = Chem.AddHs(m)
            matched = catalog.HasMatch(target, mol_with_h=mol_with_h if target is m else None)
        else:
            matched = catalog.HasMatch(target)
        if matched:
            return False, name
    return True, None


def passes_rule_set(descriptors, rule_set):
    """
    Check one molecule's descriptors against a named property rule set.
    :param descriptors: dict
        Descriptor mapping containing the keys required by rule_set.
    :param rule_set: str
        A key of RULE_SETS, e.g. "Ro5".
    :return: bool
        True when the molecule breaks no more limits than the set allows.
    """
    allowed, limits = RULE_SETS[rule_set]
    broken = 0
    for name, (low, high) in limits.items():
        value = descriptors[name]
        # SA_Score degrades to the string "N/A" without sascorer; bool is a subclass of int in Python
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{rule_set} limits {name}, but it is {value!r}, not a number")
        if not math.isfinite(value):
            return False
        if (low is not None and value < low) or (high is not None and value > high):
            broken += 1
    return broken <= allowed


def alert(df: pd.DataFrame, smi_col: str = "smiles", filters: str | list[str] | None = "NIH"):
    """
    Add structural alerts to query molecules. Input will be a pd.DataFrame. Alerts will be added as a new column.
    :param df: pd.DataFrame
        Predictions from bake(), decorate() or assemble(), or any frame with a column of smiles.
    :param smi_col: str
        Column holding the smiles strings. bake(), decorate() and assemble() all name it "smiles".
    :param filters: str | list[str] | None
        One name or several, in any mix. A structural alert catalog from _CATALOG_NAMES ("BRENK",
        "CHEMBL_Dundee", "ALL", etc), a property rule set from RULE_SETS ("Ro5", "Veber", "Egan"), a
        vendored SMARTS set from _CSV_SETS ("Bredt", "Toxicophore", etc), or "NIBR". Pass lowercase
        "all" to expand to every alert set, rule set, and NIBR; pass uppercase "ALL" for RDKit's
        FilterCatalogs.ALL (matching MolBakery(filters="ALL")). Pass None or [] to return df unchanged.
    :return: pd.DataFrame
        The same frame, modified in place and returned, with one column per name, in the order
        given. True means the molecule carries no alert from that catalog, or breaks no more limits
        than that rule set allows. A smiles RDKit cannot parse gives None rather than False, so a
        broken row shows up instead of looking like a clean pass. "NIBR" adds a second column,
        NIBR_Severity, holding the raw score so it can be thresholded instead of the default.
    """
    if smi_col not in df.columns:
        raise ValueError(f"No {smi_col!r} column to read; the frame has {list(df.columns)}")
    if not filters:
        return df
    if isinstance(filters, str):
        filters = [filters]

    # lowercase "all" expands to every filter set; uppercase "ALL" stays RDKit's FilterCatalogs.ALL
    expanded = []
    for name in filters:
        expanded += _all_filter_names() if name == "all" else [name]
    filters = list(dict.fromkeys(expanded))

    unknown = [n for n in filters
               if n not in RULE_SETS and n not in _CSV_SETS and n != "NIBR"
               and n not in _CATALOG_NAMES]
    if unknown:
        raise ValueError(f"Unknown filter(s) {unknown}. Rule sets: {', '.join(RULE_SETS)}. "
                         f"Catalogs: {', '.join(sorted(_CATALOG_NAMES))}. "
                         f"SMARTS sets: {', '.join(sorted(_CSV_SETS))}, NIBR.")

    # When all sub-catalogs of PAINS or CHEMBL are already requested, derive the composite by ANDing
    # sub-columns rather than running the same SMARTS twice.
    filter_set = set(filters)
    composite_deps = {}
    if "PAINS" in filter_set and all(sub in filter_set for sub in _PAINS_SUBS):
        composite_deps["PAINS"] = _PAINS_SUBS
    if "CHEMBL" in filter_set and all(sub in filter_set for sub in _CHEMBL_SUBS):
        composite_deps["CHEMBL"] = _CHEMBL_SUBS

    catalogs = resolve_filters(
        [n for n in filters if n not in RULE_SETS and n != "NIBR" and n not in composite_deps]
    )

    # parse once, then reuse across every name
    mols = [_parse_smiles(s) for s in df[smi_col]]
    mols_with_h = None
    kekulized = None
    rule_desc_cache = None

    def _get_mols_with_h():
        nonlocal mols_with_h
        if mols_with_h is None:
            mols_with_h = [None if m is None else Chem.AddHs(m) for m in mols]
        return mols_with_h

    def _eval_rule_set_column(rule_name: str):
        nonlocal rule_desc_cache
        _, limits = RULE_SETS[rule_name]
        req_keys = tuple(limits.keys())
        if rule_desc_cache is None:
            rule_desc_cache = [None if mol is None else {} for mol in mols]

        # Always compute unrounded rule descriptors from the parsed Mol (never trust rounded/stale df columns)
        # so alert() agrees 100% with passes_filters() on boundary molecules.
        results = []
        for idx, m in enumerate(mols):
            if m is None:
                results.append(None)
                continue
            row_desc = _compute_rule_descriptors(m, req_keys, cache=rule_desc_cache[idx])
            results.append(passes_rule_set(row_desc, rule_name))
        return results

    computed = {}
    for name in filters:
        if name in composite_deps:
            continue
        if name == "NIBR":
            # the only scored set: a bool to filter on, and the raw score to threshold yourself
            nibr_cat, _ = _nibr_catalog()
            h_list = _get_mols_with_h() if nibr_cat.needs_explicit_h else [None] * len(mols)
            severity = [None if m is None else nibr_severity(m, mol_with_h=mh) for m, mh in zip(mols, h_list)]
            computed[name] = [None if s is None else s < NIBR_EXCLUDE_SEVERITY for s in severity]
            computed[f"{name}_Severity"] = severity
        elif name in RULE_SETS:
            computed[name] = _eval_rule_set_column(name)
        else:
            cat = catalogs[name]
            if name in _KEKULIZE_SETS:
                if kekulized is None:
                    kekulized = [None if m is None else _kekulize(m) for m in mols]
                # Fail closed (False) when a valid molecule cannot be kekulized, matching passes_filters();
                # reserve None strictly for unparseable SMILES (orig_m is None).
                computed[name] = [
                    None if orig_m is None else (False if km is None else not cat.HasMatch(km))
                    for orig_m, km in zip(mols, kekulized)
                ]
            elif isinstance(cat, _SmartsCatalog) and cat.needs_explicit_h:
                h_list = _get_mols_with_h()
                computed[name] = [
                    None if m is None else not cat.HasMatch(m, mol_with_h=mh)
                    for m, mh in zip(mols, h_list)
                ]
            else:
                computed[name] = [None if m is None else not cat.HasMatch(m) for m in mols]

    for comp_name, subs in composite_deps.items():
        computed[comp_name] = [
            None if any(computed[s][i] is None for s in subs) else all(computed[s][i] for s in subs)
            for i in range(len(mols))
        ]

    # assign in the caller's exact requested column order
    for name in filters:
        df[name] = computed[name]
        if name == "NIBR":
            df[f"{name}_Severity"] = computed[f"{name}_Severity"]
    return df


"""Support functions"""


def _parse_smiles(smi):
    """Parse a SMILES string into a non-empty RDKit Mol, returning None on missing/invalid/empty input."""
    if not isinstance(smi, str) or not smi.strip():
        return None
    mol = Chem.MolFromSmiles(smi)
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    return mol


def _kekulize(m):
    """
    kekulize a molecule.
    """
    try:
        copy = Chem.Mol(m)
        Chem.Kekulize(copy, clearAromaticFlags=True)
        return copy
    except Chem.KekulizeException:
        return None


def _read_rules(filename, rule_set_name=None):
    """
    Get the rows of a vendored rules CSV, optionally only one rule_set_name.
    """
    with open(_RULES_DIR / filename, newline="") as fh:
        for row in csv.DictReader(fh):
            if rule_set_name is None or row["rule_set_name"] == rule_set_name:
                yield row


def _build_catalog(rows, set_name, *, deduplicate: bool = True, unique_entry_keys: bool = False):
    """
    Compile CSV rows into a _SmartsCatalog using pre-parsed unmerged query Mols (avoids RDKit
    MergeQueryHs() warnings and silent false negatives on explicit-H-in-OR SMARTS).
    """
    noh_catalog = FilterCatalog()
    h_catalog = FilterCatalog()
    seen = set()
    for idx, row in enumerate(rows):
        description, smarts = row["description"], row["smarts"]
        mincount = int(row.get("mincount") or 1)
        if deduplicate:
            key = (smarts, mincount)
            if key in seen:
                continue
            seen.add(key)
        query_mol = Chem.MolFromSmarts(smarts)
        if query_mol is None:
            raise ValueError(f"{set_name}: cannot parse the SMARTS for {description!r}: {smarts}")
        entry_name = f"{idx}:{description}" if unique_entry_keys else description
        entry = FilterCatalogEntry(entry_name, SmartsMatcher(entry_name, query_mol, mincount))
        if _EXPLICIT_H_SMARTS_RE.search(smarts):
            h_catalog.AddEntry(entry)
        else:
            noh_catalog.AddEntry(entry)
    catalog = _SmartsCatalog(noh_catalog, h_catalog)
    if catalog.GetNumEntries() == 0:
        raise ValueError(f"{set_name}: no rules found in the CSV")
    return catalog


@lru_cache(maxsize=None)
def _csv_catalog(name):
    """Build one CSV-backed alert set, on first use and once per process."""
    filename, rule_set_name = _CSV_SETS[name]
    return _build_catalog(_read_rules(filename, rule_set_name), name, deduplicate=True)


@lru_cache(maxsize=None)
def _nibr_catalog():
    """Build the NIBR catalog and its {entry_key: severity} map, on first use and once per process."""
    rows = list(_read_rules("nibr.csv"))
    severities = {f"{idx}:{row['description']}": int(row["severity"]) for idx, row in enumerate(rows)}
    return _build_catalog(rows, "NIBR", deduplicate=False, unique_entry_keys=True), severities


def _all_filter_names():
    """
    Used to pull all alert names for use in alert().
    :return: list[str]
        RDKit's own "ALL" is left out: it is the union of the other catalogs, so it would add a
        column that is just the AND of columns already present.
    """
    return ([n for n in sorted(_CATALOG_NAMES) if n != "ALL"]
            + list(RULE_SETS) + sorted(_CSV_SETS) + ["NIBR"])
