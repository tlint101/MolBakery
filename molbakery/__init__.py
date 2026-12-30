import importlib

# Backend-free public API exported in __all__ (safe for `from molbakery import *` on all installs)
_EXPORTS: dict[str, str] = {
    # inference
    "MolBakery": "inference",
    # descriptors
    "alert": "descriptors",
    "calculate_descriptors": "descriptors",
    "passes_filters": "descriptors",
    "resolve_filters": "descriptors",
    # decoys
    "DecoyReport": "decoys",
    "audit_decoys": "decoys",
    "plot_decoy_audit": "decoys",
    # dataset
    "ProcessDataset": "dataset",
    "Load": "dataset",
    "stream": "dataset",
    # train_common (backend-free shared helpers)
    "load_config": "train_common",
    "early_stopping": "train_common",
    "total_time": "train_common",
}

# Legacy MLX train_model aliases kept outside __all__ so `from molbakery import *` stays backend-free
# while explicit `from molbakery import Transformer` callers keep working lazily.
_LEGACY_EXPORTS: dict[str, str] = {
    "Attention": "train_model",
    "TransformerBlock": "train_model",
    "Transformer": "train_model",
    "iterate_batches": "train_model",
    "eval_fn": "train_model",
    "loss_fn": "train_model",
    "load_init_weights": "train_model",
    "save_checkpoint": "train_model",
    "load_checkpoint": "train_model",
    "main": "train_model",
}

_SUBMODULES: frozenset[str] = frozenset({
    "backends",
    "dataset",
    "train",
    "train_common",
    "train_model",
    "train_torch",
    "inference",
    "descriptors",
    "decoys",
})

__all__ = [*_EXPORTS]


def __getattr__(name: str):
    if name in _EXPORTS:
        module = importlib.import_module(f".{_EXPORTS[name]}", __name__)
        value = getattr(module, name)
        globals()[name] = value
        return value
    if name in _LEGACY_EXPORTS:
        module = importlib.import_module(f".{_LEGACY_EXPORTS[name]}", __name__)
        value = getattr(module, name)
        globals()[name] = value
        return value
    if name in _SUBMODULES:
        module = importlib.import_module(f".{name}", __name__)
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__) | _SUBMODULES)
