from __future__ import annotations

import importlib
import importlib.util
import sys
from collections.abc import Mapping
from types import ModuleType
from typing import Any

SUPPORTED_BACKENDS: tuple[str, ...] = ("mlx", "torch")
REQUIRED_METADATA_KEYS: tuple[str, ...] = (
    "vocab_size",
    "num_layers",
    "dim",
    "num_heads",
    "context_size",
)

_VALID_BACKEND_NAMES: tuple[str, ...] = ("auto", *SUPPORTED_BACKENDS)
# Remember a real mlx.core Metal init failure so we never re-enter nanobind's C++ PyInit_core
# (which aborts the process on duplicate type registration if imported a second time after failing).
_MLX_METAL_ERROR: BaseException | None = None

__all__ = [
    "SUPPORTED_BACKENDS",
    "REQUIRED_METADATA_KEYS",
    "validate_backend_name",
    "resolve_backend",
    "get_backend_module",
    "try_import_mlx_core",
    "is_mlx_usable",
    "get_mlx_metal_error",
    "resolve_dtype_from_map",
    "parse_model_metadata",
]


def _is_mlx_metal_error(exc: BaseException) -> bool:
    """Return True if exc indicates a macOS Metal initialization failure in MLX."""
    return isinstance(exc, (ImportError, RuntimeError)) and "metal" in str(exc).lower()


def get_mlx_metal_error() -> BaseException | None:
    """Return the latched MLX Metal initialization error if one occurred in this process."""
    return _MLX_METAL_ERROR


def try_import_mlx_core() -> ModuleType | None:
    """
    Attempt to import `mlx.core`, latching any Metal initialization failure process-wide so
    nanobind's C++ PyInit_core is never re-entered after failing (which would SIGABRT).
    Returns the `mlx.core` module if usable, or None if missing or Metal is unavailable.
    """
    global _MLX_METAL_ERROR
    if _MLX_METAL_ERROR is not None:
        return None
    cached = sys.modules.get("mlx.core")
    if cached is not None:
        return cached
    if not _is_module_available("mlx.core"):
        return None
    try:
        return importlib.import_module("mlx.core")
    except BaseException as exc:
        if _is_mlx_metal_error(exc):
            _MLX_METAL_ERROR = exc
            return None
        if isinstance(exc, ImportError):
            return None
        raise


def is_mlx_usable() -> bool:
    """Return True if `mlx.core` is installed and initializes cleanly in this process."""
    return try_import_mlx_core() is not None


def _is_module_available(module_name: str) -> bool:
    """Check whether a module can be imported without executing it."""
    parent = module_name.partition(".")[0] if "." in module_name else None
    parent_was_loaded = parent in sys.modules if parent is not None else True
    try:
        return importlib.util.find_spec(module_name) is not None
    except ImportError:
        return False
    except ValueError:
        # Module is already present in sys.modules with __spec__ = None (e.g. test double)
        return True
    finally:
        # find_spec("pkg.sub") imports an empty PEP 420 namespace parent into sys.modules;
        # remove it if we caused it so availability probing leaves sys.modules clean.
        if parent is not None and not parent_was_loaded and parent in sys.modules:
            mod = sys.modules[parent]
            spec = getattr(mod, "__spec__", None)
            if spec is not None and (spec.loader is None or (spec.origin is None and not spec.has_location)):
                sys.modules.pop(parent, None)


def validate_backend_name(backend: str) -> str:
    """Validate and normalize a backend selector ('auto', 'mlx', or 'torch')."""
    if not isinstance(backend, str):
        raise ValueError(
            f"backend must be a string ('auto', 'mlx', or 'torch'), got {backend!r}"
        )
    normalized = backend.strip().lower()
    if normalized not in _VALID_BACKEND_NAMES:
        raise ValueError(
            f"Unsupported backend {backend!r}; choose from {list(_VALID_BACKEND_NAMES)}"
        )
    return normalized


def resolve_backend(backend: str = "auto") -> str:
    """
    Resolve a requested backend name ('auto', 'mlx', or 'torch') to an installed backend.
    Prefers 'mlx' over 'torch' when both are installed under 'auto', and never imports either eagerly.
    """
    normalized = validate_backend_name(backend)

    if normalized == "auto":
        # Probe 'mlx.core' (not 'mlx') so an empty/stale PEP 420 'mlx/' directory cannot fool auto-detection.
        if _is_module_available("mlx.core"):
            return "mlx"
        if _is_module_available("torch"):
            return "torch"
        raise ImportError(
            "No supported MolBakery inference backend is installed (neither 'mlx' nor 'torch' was found). "
            "Install one of the optional backend extras:\n"
            '  - Apple Silicon / Linux CUDA 12 (MLX): pip install "molbakery[mlx]"\n'
            '  - Linux CUDA 13 (MLX):                 pip install "molbakery[mlx-cuda13]"\n'
            '  - PyTorch (CUDA / MPS / CPU):          pip install "molbakery[torch]"'
        )

    if normalized == "mlx":
        if not _is_module_available("mlx.core"):
            raise ImportError(
                "MolBakery backend 'mlx' was requested, but 'mlx' is not installed. "
                'Install it with `pip install "molbakery[mlx]"` (Apple Silicon / Linux CUDA 12) '
                'or `pip install "molbakery[mlx-cuda13]"` (Linux CUDA 13), '
                'or use backend="torch" with `pip install "molbakery[torch]"`.'
            )
        return "mlx"

    if not _is_module_available("torch"):
        raise ImportError(
            "MolBakery backend 'torch' was requested, but 'torch' is not installed. "
            'Install it with `pip install "molbakery[torch]"`, '
            'or use backend="mlx" with `pip install "molbakery[mlx]"` / `pip install "molbakery[mlx-cuda13]"`.'
        )
    return "torch"


def get_backend_module(backend: str = "auto") -> ModuleType:
    """Resolve and lazily import the selected backend adapter module."""
    global _MLX_METAL_ERROR
    requested = validate_backend_name(backend)
    resolved = resolve_backend(requested)
    if resolved == "mlx" and try_import_mlx_core() is None:
        if requested == "auto" and _is_module_available("torch"):
            return importlib.import_module(".torch", __name__)
        if _MLX_METAL_ERROR is not None:
            raise ImportError(str(_MLX_METAL_ERROR)) from _MLX_METAL_ERROR
    try:
        return importlib.import_module(f".{resolved}", __name__)
    except (ImportError, RuntimeError) as exc:
        # On headless/sandboxed macOS where MLX cannot initialize Metal, auto-fallback to PyTorch if installed.
        if resolved == "mlx" and _is_mlx_metal_error(exc):
            if _MLX_METAL_ERROR is None:
                _MLX_METAL_ERROR = exc
            if requested == "auto" and _is_module_available("torch"):
                return importlib.import_module(".torch", __name__)
        raise


def resolve_dtype_from_map(dtype: Any, dtype_map: Mapping[str, Any]) -> Any:
    """Validate optional inference dtype against a backend dtype map (None keeps fp32 weights)."""
    if dtype is None:
        return None
    if isinstance(dtype, str):
        key = dtype.strip().lower()
        if key not in dtype_map:
            raise ValueError(f"Unsupported dtype {dtype!r}; choose from {sorted(dtype_map)} or None")
        return dtype_map[key]
    if dtype in dtype_map.values():
        return dtype
    raise ValueError(f"Unsupported dtype {dtype!r}; choose from {sorted(dtype_map)} or None")


def parse_model_metadata(
    config: Mapping[str, Any] | None,
    model_path: Any,
    vocab_size: int | None = None,
) -> tuple[int, int, int, int]:
    """
    Validate a .safetensors model metadata header and return (num_layers, dim, num_heads, context_size).
    Raises ValueError on missing config/keys, vocab mismatch, or invalid Transformer dimensions.
    """
    if not config:
        raise ValueError(f"No model config in {model_path} — was it saved by an older train_model.py?")
    missing_keys = [k for k in REQUIRED_METADATA_KEYS if k not in config]
    if missing_keys:
        raise ValueError(f"Model metadata in {model_path} is missing required key(s): {missing_keys}")
    try:
        cfg_vocab = int(config["vocab_size"])
        num_layers = int(config["num_layers"])
        dim = int(config["dim"])
        num_heads = int(config["num_heads"])
        context_size = int(config["context_size"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid non-integer model metadata in {model_path}: {exc}") from exc

    if vocab_size is not None and cfg_vocab != vocab_size:
        raise ValueError(
            f"Model was trained with vocab_size={config['vocab_size']}, "
            f"but tokenizer has {vocab_size}"
        )
    if cfg_vocab < 1 or num_layers < 1 or dim < 1 or num_heads < 1 or context_size < 1:
        raise ValueError(
            f"Invalid model metadata in {model_path}: vocab_size={cfg_vocab}, num_layers={num_layers}, "
            f"dim={dim}, num_heads={num_heads}, context_size={context_size} must all be >= 1"
        )
    if dim % num_heads != 0:
        raise ValueError(
            f"Invalid model metadata in {model_path}: dim ({dim}) must be divisible by num_heads ({num_heads})"
        )
    head_dim = dim // num_heads
    if head_dim % 2 != 0:
        raise ValueError(
            f"Invalid model metadata in {model_path}: head_dim ({head_dim}) must be even for RoPE"
        )
    return num_layers, dim, num_heads, context_size
