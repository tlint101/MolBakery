"""Unified backend-free training CLI dispatcher (`molbakery-train` / `python -m molbakery.train`).

Imports neither `mlx` nor `torch` eagerly: `--help` displays `--backend {auto,mlx,torch}`
alongside all shared training flags without touching any backend, and execution lazily
dispatches in-process to `molbakery.train_model.run_cli` or `molbakery.train_torch.run_cli`.
"""

from __future__ import annotations

import importlib
import os
import sys
from typing import Optional, Sequence

from molbakery.backends import (
    _is_module_available,
    get_mlx_metal_error,
    is_mlx_usable,
    resolve_backend,
    validate_backend_name,
)
from molbakery.train_common import build_train_arg_parser, load_config

_DESCRIPTION = "Train a decoder-only Transformer LM with MLX or PyTorch."


def _extract_backend_arg(argv: list[str], parser) -> tuple[str, list[str]]:
    """Extract and strip `--backend` from `argv` while applying `CLI > YAML > default` precedence."""
    # Check -h / --help before consuming option values so e.g. `--backend --help` shows help cleanly
    for tok in argv:
        if tok == "--":
            break
        if tok in ("-h", "--help"):
            parser.parse_args(["--help"])

    cli_backend: Optional[str] = None
    config_path: Optional[str] = None
    forwarded: list[str] = []
    i = 0
    n = len(argv)
    while i < n:
        tok = argv[i]
        if tok == "--":
            forwarded.extend(argv[i:])
            break
        if tok == "--backend":
            if i + 1 >= n:
                parser.error("argument --backend: expected one argument")
            cli_backend = argv[i + 1]
            i += 2
            continue
        if tok.startswith("--backend="):
            cli_backend = tok.split("=", 1)[1]
            i += 1
            continue
        if tok == "--config":
            forwarded.append(tok)
            if i + 1 < n:
                config_path = argv[i + 1]
                forwarded.append(argv[i + 1])
                i += 2
            else:
                i += 1
            continue
        if tok.startswith("--config="):
            config_path = tok.split("=", 1)[1]
            forwarded.append(tok)
            i += 1
            continue
        forwarded.append(tok)
        i += 1

    if cli_backend is not None:
        raw_backend = cli_backend
    elif config_path is not None and os.path.exists(config_path):
        try:
            cfg = load_config(config_path)
        except ValueError as exc:
            parser.error(str(exc))
        if "backend" in cfg:
            raw_backend = cfg["backend"]
        else:
            raw_backend = "auto"
    else:
        raw_backend = "auto"

    try:
        normalized = validate_backend_name(raw_backend)
    except ValueError as exc:
        parser.error(str(exc))
    return normalized, forwarded


def _env_int(name: str, default: int = 1) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Entry point for `molbakery-train` and `python -m molbakery.train`."""
    raw_argv = list(sys.argv[1:]) if argv is None else list(argv)
    parser = build_train_arg_parser(include_backend=True, description=_DESCRIPTION)
    requested_backend, forwarded_argv = _extract_backend_arg(raw_argv, parser)

    world_size_env = _env_int("WORLD_SIZE", 1)
    mpi_size_env = _env_int("OMPI_COMM_WORLD_SIZE", 1)
    is_torchrun = world_size_env > 1 or bool(os.environ.get("TORCHELASTIC_RUN_ID"))
    is_mpirun = mpi_size_env > 1

    if requested_backend == "auto" and is_torchrun and not is_mpirun:
        if not _is_module_available("torch"):
            raise ImportError(
                f"Multi-rank torchrun environment detected (WORLD_SIZE={world_size_env}), "
                f"but 'torch' is not installed. Install it with `pip install \"molbakery[torch]\"`, "
                f"or use mpirun with `--backend mlx`."
            )
        resolved_backend = "torch"
    else:
        resolved_backend = resolve_backend(requested_backend)
        if resolved_backend == "mlx" and not is_mlx_usable():
            metal_err = get_mlx_metal_error()
            if requested_backend == "auto" and _is_module_available("torch"):
                resolved_backend = "torch"
            elif metal_err is not None:
                raise ImportError(str(metal_err)) from metal_err

    if resolved_backend == "mlx" and is_torchrun and not is_mpirun:
        raise RuntimeError(
            f"torchrun launched WORLD_SIZE={world_size_env} ranks, which MLX (`train_model`) does not "
            f"coordinate. Pass `--backend torch` with `torchrun`, or launch multi-rank MLX training with `mpirun`."
        )
    if resolved_backend == "torch" and is_mpirun and not is_torchrun:
        raise RuntimeError(
            f"mpirun launched {mpi_size_env} ranks, which PyTorch DDP (`train_torch`) does not coordinate. "
            f"Launch multi-GPU PyTorch training with `torchrun`, or use `--backend mlx` with `mpirun`."
        )

    trainer_module = "molbakery.train_model" if resolved_backend == "mlx" else "molbakery.train_torch"
    trainer = importlib.import_module(trainer_module)
    trainer.run_cli(forwarded_argv)


if __name__ == "__main__":
    main()
