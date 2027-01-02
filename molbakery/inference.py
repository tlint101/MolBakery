from __future__ import annotations

from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
import contextlib
import math
import os
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

if TYPE_CHECKING:
    from molbakery.decoys import _DecoyPool
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from tqdm import tqdm
from tokenizers import Tokenizer
from molbakery.backends import (
    _is_module_available,
    get_backend_module,
    get_mlx_metal_error,
    resolve_backend,
    try_import_mlx_core,
    validate_backend_name,
)
from molbakery.descriptors import (
    DESCRIPTOR_COLUMNS,
    calculate_descriptors,
    calculate_descriptors_batch,
    passes_filters,
    resolve_filters,
)


def _decode_safe_mol(safe_str: str, *, _mute_logs: bool = True) -> Chem.Mol | None:
    """
    Fast direct RDKit decode equivalent to
    ``safe.decode(safe_str, as_mol=True, fix=False, remove_dummies=False)`` without
    instantiating SAFEConverter or toggling datamol's RDKit log blocker per molecule.
    Callers already inside an outer ``rdBase.BlockLogs()`` block may pass ``_mute_logs=False``.
    """
    if not isinstance(safe_str, str):
        return None
    try:
        with rdBase.BlockLogs() if _mute_logs else contextlib.nullcontext():
            mol = Chem.MolFromSmiles(safe_str)
            if mol is not None and any(atom.GetAtomicNum() == 1 for atom in mol.GetAtoms()):
                mol = Chem.RemoveHs(mol, updateExplicitCount=True)
    except Exception:
        return None
    return mol


def _effective_batch_size(batch_size: int, n_mols: int) -> int:
    """Cap batch_size cleanly for small n_mols while keeping >= 2x headroom (floor 16) for drops."""
    return min(batch_size, max(16, n_mols * 2))


def _validate_temp(temp: float) -> float:
    if isinstance(temp, bool) or not isinstance(temp, (int, float)) or not math.isfinite(temp) or temp < 0:
        raise ValueError(f"temp must be a finite number >= 0, got {temp!r}")
    return float(temp)


def _validate_non_negative_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be an integer >= 0, got {value!r}")
    return value


def _validate_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be an integer >= 1, got {value!r}")
    return value


def _prep_core_query(smiles: str) -> tuple[Chem.Mol | None, float | None, float | None, int]:
    """
    Build a dummy-stripped substructure query Mol (preserving aromaticity for HasSubstructMatch),
    H-capped core MW/LogP (handles ring-N wildcards like pyrrole), and original ring count.
    """
    orig = Chem.MolFromSmiles(smiles)
    if orig is None:
        return None, None, None, 0
    rw_q = Chem.RWMol(orig)
    for idx in sorted([a.GetIdx() for a in rw_q.GetAtoms() if a.GetAtomicNum() == 0], reverse=True):
        rw_q.RemoveAtom(idx)
    query = rw_q.GetMol()
    query.UpdatePropertyCache(strict=False)

    rw_c = Chem.RWMol(orig)
    for atom in rw_c.GetAtoms():
        if atom.GetAtomicNum() == 0:
            atom.SetAtomicNum(1)
            atom.SetIsotope(0)
            atom.SetAtomMapNum(0)
            atom.SetNumExplicitHs(0)
            atom.SetFormalCharge(0)
    try:
        cap = Chem.RemoveHs(rw_c.GetMol())
        mw = float(Descriptors.MolWt(cap))
        logp = float(Descriptors.MolLogP(cap))
    except Exception:
        mw, logp = None, None
    return query, mw, logp, int(orig.GetRingInfo().NumRings())


DEFAULT_HF_REPO: str = "Tlint101/MolBakery-76M-base"
DEFAULT_MODEL_DIR: Path = Path("model")
DEFAULT_TOKENS_FILENAME: str = "tokens.json"

# Short preset aliases -> (Hugging Face repo_id, weight filename inside repo)
HF_MODEL_PRESETS: dict[str, tuple[str, str]] = {
    "76m-base": ("Tlint101/MolBakery-76M-base", "MolBakery-76M-base.safetensors"),
    "76m": ("Tlint101/MolBakery-76M-base", "MolBakery-76M-base.safetensors"),
    "molbakery-76m-base": ("Tlint101/MolBakery-76M-base", "MolBakery-76M-base.safetensors"),
    "152m-base": ("Tlint101/MolBakery-152M-base", "MolBakery-152M-base.safetensors"),
    "152m": ("Tlint101/MolBakery-152M-base", "MolBakery-152M-base.safetensors"),
    "molbakery-152m-base": ("Tlint101/MolBakery-152M-base", "MolBakery-152M-base.safetensors"),
    "304m-base": ("Tlint101/MolBakery-304M-base", "MolBakery-304M-base.safetensors"),
    "304m": ("Tlint101/MolBakery-304M-base", "MolBakery-304M-base.safetensors"),
    "molbakery-304m-base": ("Tlint101/MolBakery-304M-base", "MolBakery-304M-base.safetensors"),
    "76m-kinome": ("Tlint101/MolBakery-76M-kinome", "MolBakery-76M-kinome.safetensors"),
    "molbakery-76m-kinome": ("Tlint101/MolBakery-76M-kinome", "MolBakery-76M-kinome.safetensors"),
}

_HF_REPO_SEGMENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_LOCAL_FILE_SUFFIXES = frozenset({".safetensors", ".json", ".pt", ".pth", ".bin", ".yaml", ".yml"})


def _resolve_hf_target(spec: str | None) -> tuple[str, str] | None:
    """
    Resolve a default/preset model name or ``owner/repo`` Hugging Face repo ID to
    ``(repo_id, weight_filename)``. Returns ``None`` for local file paths.
    """
    if spec is None:
        return HF_MODEL_PRESETS["76m-base"]
    if not isinstance(spec, str):
        return None

    cleaned = spec.strip()
    if not cleaned:
        return None
    preset = HF_MODEL_PRESETS.get(cleaned.lower())
    if preset is not None:
        return preset

    if cleaned.startswith((".", "/", "~")) or "\\" in cleaned:
        return None
    parts = cleaned.split("/")
    if len(parts) != 2:
        return None
    owner, repo = parts
    if not (_HF_REPO_SEGMENT_RE.match(owner) and _HF_REPO_SEGMENT_RE.match(repo)):
        return None
    if Path(repo).suffix.lower() in _LOCAL_FILE_SUFFIXES:
        return None
    if Path(cleaned).exists():
        return None
    return cleaned, f"{repo}.safetensors"


def _download_hf_file(
        repo_id: str,
        filename: str,
        dest_path: Path,
        *,
        hf_token: str | bool | None = None,
        verbose: bool = False,
) -> Path:
    """
    Download a single file from Hugging Face directly to ``dest_path`` using a temporary staging
    directory that is immediately removed, leaving no ``~/.cache`` or ``model/.cache`` folder behind.
    """
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise ImportError(
            "Automatic model download requires 'huggingface-hub'. "
            "Install it with `pip install huggingface-hub` or pass explicit local model_path and token_path."
        ) from exc

    parent_existed = dest_path.parent.exists()
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if verbose:
        print(f"Downloading {filename} from Hugging Face ({repo_id}) to {dest_path}...")
    try:
        with tempfile.TemporaryDirectory(prefix=".molbakery_dl_", dir=dest_path.parent) as tmp_dir:
            downloaded = hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                cache_dir=tmp_dir,
                token=hf_token,
            )
            real_src = Path(os.path.realpath(downloaded))
            tmp_root = Path(tmp_dir).resolve()
            dest_resolved = dest_path.resolve()
            if real_src != dest_resolved:
                if real_src.is_relative_to(tmp_root):
                    os.replace(real_src, dest_path)
                else:
                    # Preserve external files (e.g., mocked fixtures in tests) while keeping atomic replacement
                    tmp_copy = tmp_root / f"{dest_path.name}.partial"
                    shutil.copy2(real_src, tmp_copy)
                    os.replace(tmp_copy, dest_path)
    except BaseException:
        if not parent_existed:
            try:
                dest_path.parent.rmdir()
            except OSError:
                pass
        raise
    return dest_path


class MolBakery:
    def __init__(
            self,
            model_path: str | Path | None = None,
            token_path: str | Path | None = None,
            filters: str | list[str] | None = "PAINS",
            backend: str = "auto",
            *,
            model_dir: str | Path | None = None,
            hf_token: str | bool | None = None,
            verbose: bool = True,
    ):
        """
        :param model_path: str | Path | None
            Uses teh 76M-base model by default. If no direct file path given, models will be downloaded from HuggingFace
            accrodingly.
        :param token_path: str | Path | None
            Path to the ``tokens.json`` the model was trained with. If None given, tokens will use the ones downloaded
            from the HuggingFace repository.
        :param filters: str | list[str] | None
            The structural alert(s) or property rule set(s) every generated molecule must pass. Pass None to bypass.
            This filter will apply to bake(), decorate(), and assemble() (char() ignores self.filters
            so decoy pools stay unbiased). To report on other catalogs without dropping
            molecules, run descriptors.alert() over the returned frame instead. Available names are ALL, PAINS,
            PAINS_A, PAINS_B, PAINS_C, CHEMBL, CHEMBL_BMS, CHEMBL_Dundee, CHEMBL_Glaxo, CHEMBL_Inpharmatica,
            CHEMBL_LINT, CHEMBL_MLSMR, CHEMBL_SureChEMBL, BRENK, NIH, ZINC, Ro5, Veber, Egan, Bredt, and the 15
            literature alert sets in descriptors._CSV_SETS (Toxicophore, Skin, Electrophilic, etc).
            NOTE: PAINS is exactly PAINS_A + PAINS_B + PAINS_C, CHEMBL is exactly the seven CHEMBL_* sets,
            and ALL is RDKit's FilterCatalogs.ALL.
            NOTE: NIBR is scored, not pass/fail, so it cannot gate here - use descriptors.alert(df, filters="NIBR").
        :param backend: str
            Inference backend selection: "auto" (prefers "mlx" if installed, else "torch"), "mlx", or "torch".
        :param model_dir: str | Path | None
            Visible local directory used to search for and download Hugging Face models (default: ``model/``).
            Only valid when ``model_path`` is ``None`` or a Hugging Face preset/repo ID.
        :param hf_token: str | bool | None
            Optional Hugging Face access token for private repositories (defaults to local HF login / ``HF_TOKEN``).
        :param verbose: bool
            If True (default), print backend usage statement.
        """
        self._requested_backend = validate_backend_name(backend)
        self._hf_repo_id: str | None = None
        self._hf_model_filename: str | None = None
        self._hf_token_filename: str | None = None
        self._hf_token = hf_token

        if isinstance(model_path, str) and not model_path.strip():
            raise ValueError("model_path cannot be an empty string.")
        if isinstance(token_path, str) and not token_path.strip():
            raise ValueError("token_path cannot be an empty string.")
        if model_path is None and token_path is not None:
            raise ValueError("token_path cannot be provided without model_path.")

        hf_target = _resolve_hf_target(model_path) if token_path is None else None
        if hf_target is not None:
            repo_id, weight_filename = hf_target
            target_dir = Path(model_dir) if model_dir is not None else DEFAULT_MODEL_DIR
            self._hf_repo_id = repo_id
            self._hf_model_filename = weight_filename
            self._hf_token_filename = DEFAULT_TOKENS_FILENAME
            self.model_path: str | Path = target_dir / weight_filename
            self.token_path: str | Path = target_dir / DEFAULT_TOKENS_FILENAME
        else:
            if model_dir is not None:
                raise ValueError(
                    "model_dir cannot be combined with explicit local model_path/token_path; "
                    "pass model_dir only with MolBakery() or a Hugging Face model name/repo ID."
                )
            self.model_path = model_path
            self.token_path = (
                Path(model_path).parent / DEFAULT_TOKENS_FILENAME if token_path is None else token_path
            )

        self.filters = resolve_filters(filters)
        self.model = None
        self.tokenizer = None
        self.context_size = None  # safety stop for generation
        self._backend_mod = None
        self._backend_name: str | None = None
        self._device: str | None = None
        self.last_decoy_report = None
        self.last_generation_report = None
        # special token ids for generation
        self._start_id = None
        self._end_id = None

        if verbose:
            try:
                resolved = resolve_backend(self._requested_backend)
            except ImportError:
                resolved = None
            if resolved == "mlx" and self._requested_backend == "auto" and get_mlx_metal_error() is not None:
                resolved = "torch" if _is_module_available("torch") else None
            if resolved is not None:
                label = "MLX" if resolved == "mlx" else "Torch"
                print(f"Backend set to {label}")

    @property
    def backend(self) -> str | None:
        """Resolved inference backend name ("mlx" or "torch"), or None before load_model()."""
        return self._backend_name

    @property
    def device(self) -> str | None:
        """Resolved inference device string (e.g. "gpu", "cuda", "mps", "cpu"), or None before load_model()."""
        return self._device

    def _is_native_model(self) -> bool:
        """Return True when self.model is a native Transformer from the active backend."""
        return bool(self._backend_mod is not None and self._backend_mod.is_native_model(self.model))

    def _resolve_model_files(self, *, verbose: bool = False) -> tuple[Path, Path]:
        """
        Ensure ``self.model_path`` and ``self.token_path`` exist on disk.
        For Hugging Face models, downloads only missing file(s) into the visible target directory.
        For explicit local paths, never downloads and raises ``FileNotFoundError`` if either file is missing.
        """
        model_file = Path(self.model_path)
        token_file = Path(self.token_path)

        if self._hf_repo_id is not None:
            if not model_file.is_file():
                _download_hf_file(
                    self._hf_repo_id,
                    self._hf_model_filename,
                    model_file,
                    hf_token=self._hf_token,
                    verbose=verbose,
                )
                try:
                    from huggingface_hub import get_hf_file_metadata, hf_hub_url

                    get_hf_file_metadata(
                        url=hf_hub_url(repo_id=self._hf_repo_id, filename="config.json"),
                        token=self._hf_token,
                    )
                except Exception:
                    pass
            if not token_file.is_file():
                _download_hf_file(
                    self._hf_repo_id,
                    self._hf_token_filename,
                    token_file,
                    hf_token=self._hf_token,
                    verbose=verbose,
                )

        missing_parts: list[str] = []
        if not model_file.is_file():
            missing_parts.append(f"Model file does not exist: {model_file}")
        if not token_file.is_file():
            missing_parts.append(f"Token file does not exist: {token_file}")
        if missing_parts:
            raise FileNotFoundError("; ".join(missing_parts))

        return model_file, token_file

    def _ensure_tokenizer(self):
        if self.tokenizer is None:
            token_file = Path(self.token_path)
            if not token_file.is_file():
                raise FileNotFoundError(f"Token file does not exist: {token_file}")
            self.tokenizer = Tokenizer.from_file(str(token_file))
        if self._start_id is None:
            self._start_id = self.tokenizer.token_to_id("<START>")
        if self._end_id is None:
            self._end_id = self.tokenizer.token_to_id("<END>")
        if self._start_id is None:
            raise ValueError(f"{self.token_path} has no <START> token")
        if self._end_id is None:
            raise ValueError(f"{self.token_path} has no <END> token")

    def load_model(self, verbose: bool = False, dtype=None, device: str | None = None):
        """
        Load model and tokenizer. Model shape is read from the .safetensors header written by training.
        When initialized with default or Hugging Face model names, missing files are downloaded directly
        into ``model/`` (or ``model_dir``) before loading. Explicit local paths must already exist on disk.
        :param verbose: bool
            Whether to output loading details.
        :param dtype: str | Any | None
            Optional inference weight dtype ("float32", "bfloat16", "float16", or a backend-native dtype)
            applied strictly AFTER strict .safetensors loading. Defaults to None (keeps fp32 weights as saved).
        :param device: str | None
            Optional target device ("cuda", "mps", "cpu", "gpu", etc., depending on backend).
            Defaults to None (auto-selects best available device for the resolved backend).
        :return:
        """
        requested_backend = self._requested_backend
        if requested_backend == "auto" and device is not None:
            dev_mod = type(device).__module__
            dev_key = str(device).strip().lower() if isinstance(device, str) else ""
            is_torch_device_hint = (
                    dev_mod == "torch"
                    or dev_mod.startswith("torch.")
                    or dev_key in ("mps", "mps:0", "cuda")
                    or dev_key.startswith("cuda:")
            )
            if is_torch_device_hint and _is_module_available("torch"):
                requested_backend = "torch"

        backend_mod = get_backend_module(requested_backend)
        backend_mod.resolve_dtype(dtype)
        backend_mod.resolve_device(device)

        model_file, token_file = self._resolve_model_files(verbose=verbose)

        if verbose:
            print(f"Loading tokenizer from {token_file}...")
        tokenizer = Tokenizer.from_file(str(token_file))
        vocab_size = tokenizer.get_vocab_size()

        model, context_size, resolved_device = backend_mod.load_model(
            model_file,
            vocab_size,
            dtype=dtype,
            device=device,
            verbose=verbose,
        )

        self.tokenizer = tokenizer
        self._start_id = None
        self._end_id = None
        self.context_size = context_size
        self.model = model
        self._backend_mod = backend_mod
        self._backend_name = backend_mod.BACKEND_NAME
        self._device = resolved_device
        if verbose:
            print(f"Model Loaded Successfully! (backend={self._backend_name}, device={self._device})")

    @staticmethod
    def _sample_next_tokens(next_token_logits: Any, temp: float) -> Any:
        """Sample next token IDs with shape [B, 1]. Uses argmax when temp == 0 or 1/temp overflows fp32."""
        mod = type(next_token_logits).__module__
        if mod == "mlx" or mod.startswith("mlx."):
            from molbakery.backends import mlx as mlx_backend

            return mlx_backend.sample_next_tokens(next_token_logits, temp)
        if mod == "torch" or mod.startswith("torch."):
            from molbakery.backends import torch as torch_backend

            return torch_backend.sample_next_tokens(next_token_logits, temp)

        arr = np.asarray(next_token_logits, dtype=np.float64)
        if temp == 0 or (1.0 / temp) > 1e38:
            return np.argmax(arr, axis=-1, keepdims=True).astype(np.int64)
        row_max = np.max(arr, axis=-1, keepdims=True)
        shifted = (arr - np.where(np.isfinite(row_max), row_max, 0.0)) * (1.0 / temp)
        exp_logits = np.exp(shifted)
        probs = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)
        cdf = np.cumsum(probs, axis=-1)
        cdf[..., -1] = 1.0
        u = np.random.random(size=(*probs.shape[:-1], 1))
        return np.argmax(u < cdf, axis=-1)[..., None].astype(np.int64)

    def _make_stub_token_array(self, rows: list[list[int]]) -> tuple[Any, str]:
        """Build initial token batch array for uncached stub models without eager backend imports."""
        if self._backend_name == "torch":
            try:
                import torch

                return torch.tensor(rows, dtype=torch.long), "torch"
            except ImportError:
                pass
        if self._backend_name == "mlx":
            mx = try_import_mlx_core()
            if mx is not None:
                return mx.array(rows), "mlx"
        mx = try_import_mlx_core()
        if mx is not None:
            return mx.array(rows), "mlx"
        if _is_module_available("torch"):
            try:
                import torch

                return torch.tensor(rows, dtype=torch.long), "torch"
            except ImportError:
                pass
        return np.asarray(rows, dtype=np.int64), "numpy"

    @staticmethod
    def _concat_stub_tokens(
            current_tokens: Any,
            next_tokens: Any,
            next_vals: list[list[int]],
            arr_kind: str,
    ) -> Any:
        """Append sampled next_tokens [B, 1] onto current_tokens [B, T] matching the stub array library."""
        next_mod = type(next_tokens).__module__
        if arr_kind == "mlx":
            import mlx.core as mx

            nt = (
                next_tokens
                if (next_mod == "mlx" or next_mod.startswith("mlx."))
                else mx.array(next_vals, dtype=current_tokens.dtype)
            )
            return mx.concatenate([current_tokens, nt], axis=1)
        if arr_kind == "torch":
            import torch

            if next_mod == "torch" or next_mod.startswith("torch."):
                nt = next_tokens.to(device=current_tokens.device, dtype=current_tokens.dtype)
            else:
                nt = torch.tensor(next_vals, dtype=current_tokens.dtype, device=current_tokens.device)
            return torch.cat([current_tokens, nt], dim=1)
        nt = np.asarray(next_vals, dtype=current_tokens.dtype)
        return np.concatenate([current_tokens, nt], axis=1)

    def _generate_batch(
            self,
            batch_size: int,
            temp: float,
            prompt_ids: list[int] | None = None,
            return_finished: bool = False,
    ) -> list[str] | tuple[list[str], list[bool]]:
        """
        Generate one batch of raw SAFE completions, sampling until every sequence emits <END>
        or hits context_size. Shared by bake(), metrics(), decorate(), and assemble().
        Uses backend-native external KV-caching, shared B=1 prompt prefill, and active-slot
        compaction when self.model is a native backend Transformer; falls back to full-prefix
        evaluation for lightweight test stubs.
        :param batch_size: int
            Number of sequences to generate in parallel.
        :param temp: float
            Sampling temperature (0 for greedy decoding).
        :param prompt_ids: list[int] | None
            Optional prefix token IDs (including <START>). Defaults to [<START>].
        :param return_finished: bool
            If True, also return a list[bool] indicating which lanes terminated cleanly with <END>.
        :return: list[str] | tuple[list[str], list[bool]]
            Decoded completion strings (excluding prompt_ids), plus finished flags when return_finished=True.
        """
        self._require_loaded()
        batch_size = _validate_positive_int(batch_size, "batch_size")
        temp = _validate_temp(temp)
        self._ensure_tokenizer()

        base_prompt = [self._start_id] if prompt_ids is None else list(prompt_ids)
        if not base_prompt:
            raise ValueError("prompt_ids must contain at least one token")
        if len(base_prompt) >= self.context_size:
            raise ValueError(
                f"Prompt length ({len(base_prompt)} tokens) meets or exceeds model context_size ({self.context_size})."
            )
        max_new_tokens = self.context_size - len(base_prompt)

        if self._is_native_model():
            # Avoid per-token wrapper dispatch unless _sample_next_tokens was overridden/monkeypatched.
            use_native_sampler = (
                    type(self)._sample_next_tokens is _DEFAULT_SAMPLE_NEXT_TOKENS
                    and "_sample_next_tokens" not in self.__dict__
            )
            batch_generated_tokens, finished_mask = self._backend_mod.generate_batch(
                self.model,
                base_prompt,
                batch_size=batch_size,
                max_new_tokens=max_new_tokens,
                temp=temp,
                end_id=self._end_id,
                context_size=self.context_size,
                sample_fn=None if use_native_sampler else self._sample_next_tokens,
            )
        else:
            # Uncached fallback for lightweight test stubs (e.g., ConstantLogits, ScriptedModel)
            finished_mask = [False] * batch_size
            batch_generated_tokens = [[] for _ in range(batch_size)]
            current_tokens, arr_kind = self._make_stub_token_array([base_prompt] * batch_size)
            for _ in range(max_new_tokens):
                logits = self.model(current_tokens)
                next_token_logits = logits[:, -1, :]  # [batch_size, vocab_size]
                next_tokens = self._sample_next_tokens(next_token_logits, temp)
                next_vals = next_tokens.tolist() if hasattr(next_tokens, "tolist") else next_tokens
                current_tokens = self._concat_stub_tokens(current_tokens, next_tokens, next_vals, arr_kind)

                all_finished = True
                for i, val in enumerate(next_vals):
                    token_id = val[0]
                    if not finished_mask[i]:
                        if token_id == self._end_id:
                            finished_mask[i] = True
                        else:
                            batch_generated_tokens[i].append(token_id)
                            all_finished = False

                if all_finished:
                    break

        decoded = [s.strip() for s in self.tokenizer.decode_batch(batch_generated_tokens, skip_special_tokens=True)]
        if return_finished:
            return decoded, finished_mask
        return decoded

    def _generate_candidates(
            self,
            *,
            n_mols: int,
            max_attempts: int,
            batch_size: int,
            temp: float,
            verbose: bool,
            desc: str,
            summary_task: str,
            prompt_specs: list[tuple[list[int], str]] | None = None,
            prompt_ids: list[int] | None = None,
            safe_prefix: str = "",
            require_ring: bool = False,
            min_heavy_atoms: int | None = None,
            max_heavy_atoms: int | None = None,
            prompt_labels: list[str] | None = None,
            query_smiles: str | None = None,
            frag_smiles: tuple[str, str] | None = None,
            frag_heavy_atoms: int | None = None,
            apply_filters: bool = True,
            compute_descriptors: bool = True,
            print_summary: bool = True,
            cap_batch_size: bool = True,
            seen: set[str] | None = None,
            exclude_smiles: str | None = None,
            min_tanimoto: float | None = None,
            ref_fp: Any = None,
            fp_gen: Any = None,
            stats_out: dict[str, int] | None = None,
            pbar: Any = None,
    ) -> list[dict[str, Any]]:
        """
        Unified batched generation + strict SAFE decode + dedup + filter loop shared by
        bake(), decorate(), and assemble().
        """
        self._require_loaded()
        n_mols = _validate_non_negative_int(n_mols, "n_mols")
        max_attempts = _validate_non_negative_int(max_attempts, "max_attempts")
        batch_size = _validate_positive_int(batch_size, "batch_size")
        temp = _validate_temp(temp)
        self._ensure_tokenizer()

        if prompt_specs is None:
            prompt_specs = [(prompt_ids, safe_prefix)]
        for p_ids, _ in prompt_specs:
            if p_ids is not None and len(p_ids) >= self.context_size:
                raise ValueError(
                    f"Prompt length ({len(p_ids)} tokens) meets or exceeds model context_size ({self.context_size})."
                )

        rows: list[dict[str, Any]] = []
        seen_set: set[str] = set() if seen is None else seen
        rejected: dict[str, int] = {}
        funnel = {
            "generated": 0,
            "evaluated": 0,
            "incomplete": 0,
            "empty": 0,
            "invalid": 0,
            "disconnected": 0,
            "dummy": 0,
            "acyclic": 0,
            "excluded": 0,
            "duplicate": 0,
            "filtered": 0,
            "kept": 0,
        }

        if n_mols == 0 or max_attempts == 0:
            if print_summary:
                self.last_generation_report = {
                    "task": summary_task,
                    "n_requested": n_mols,
                    "attempts": 0,
                    "elapsed_s": 0.0,
                    "mols_per_sec": 0.0,
                    "funnel": funnel,
                    "rejected": {},
                    "int_div1": None,
                    "mean_pairwise_tanimoto": None,
                    "unique_scaffolds": 0 if summary_task == "bake" else None,
                    "properties": {},
                }
            if stats_out is not None:
                stats_out.update(funnel)
            return rows

        # Auto-cap batch size for small n_mols while keeping headroom for invalid/filter rejections;
        # greedy decoding on a stateless native Transformer is deterministic per distinct prompt:
        # 1 lane per prompt, at most len(prompt_specs) attempts.
        eff_batch_size = _effective_batch_size(batch_size, n_mols) if cap_batch_size else batch_size
        eff_max_attempts = max_attempts
        if temp == 0 and self._is_native_model():
            eff_batch_size = 1
            eff_max_attempts = min(max_attempts, len(prompt_specs))

        attempts = 0
        generated_total = 0
        added_mols: list[Chem.Mol] = []
        prompt_hits: dict[str, int] = {lbl: 0 for lbl in prompt_labels} if prompt_labels else {}
        use_batch_descriptors = type(self)._row is _DEFAULT_ROW and "_row" not in self.__dict__
        filter_flags = {name: True for name in self.filters}
        t0 = time.perf_counter()

        def _process_batch(
                raw_batch: list[str],
                finished_flags: list[bool],
                cur_prefix: str,
                cur_label: str | None,
        ) -> None:
            batch_kept: list[tuple[str, Chem.Mol, dict[str, Any], float | None]] = []
            with rdBase.BlockLogs():
                for raw_string, finished in zip(raw_batch, finished_flags):
                    if len(rows) + len(batch_kept) >= n_mols:
                        break
                    funnel["evaluated"] += 1

                    if not finished:
                        funnel["incomplete"] += 1
                        if verbose:
                            print(f"[Failed] {cur_prefix}{raw_string}")
                        continue

                    if cur_prefix and not raw_string:
                        funnel["empty"] += 1
                        if verbose:
                            print(f"[Failed] {cur_prefix}")
                        continue

                    candidate_str = f"{cur_prefix}{raw_string}" if cur_prefix else raw_string
                    mol = _decode_safe_mol(candidate_str, _mute_logs=False)

                    if mol is None or mol.GetNumAtoms() == 0:
                        funnel["invalid"] += 1
                        if verbose:
                            print(f"[Failed] {candidate_str}")
                        continue

                    if "." in candidate_str and len(Chem.GetMolFrags(mol)) != 1:
                        funnel["disconnected"] += 1
                        if verbose:
                            print(f"[Failed] {candidate_str}")
                        continue

                    # Reject any unclosed wildcard/dummy atoms remaining in the decoded graph
                    if any(atom.GetAtomicNum() == 0 for atom in mol.GetAtoms()):
                        funnel["dummy"] += 1
                        if verbose:
                            print(f"[Failed] {candidate_str}")
                        continue

                    if require_ring and mol.GetRingInfo().NumRings() == 0:
                        funnel["acyclic"] += 1
                        if verbose:
                            print(f"[Acyclic] {Chem.MolToSmiles(mol, canonical=True)}")
                        continue

                    canonical = Chem.MolToSmiles(mol, canonical=True)
                    if exclude_smiles is not None and canonical == exclude_smiles:
                        funnel["excluded"] += 1
                        if verbose:
                            print(f"[Filtered: ExactQuery] {canonical}")
                        continue

                    if canonical in seen_set:
                        funnel["duplicate"] += 1
                        if verbose:
                            print(f"[Duplicate] {canonical}")
                        continue

                    if min_heavy_atoms is not None or max_heavy_atoms is not None:
                        n_heavy = mol.GetNumHeavyAtoms()
                        if (min_heavy_atoms is not None and n_heavy < min_heavy_atoms) or (
                                max_heavy_atoms is not None and n_heavy > max_heavy_atoms
                        ):
                            seen_set.add(canonical)
                            funnel["filtered"] += 1
                            rejected["LinkerLength"] = rejected.get("LinkerLength", 0) + 1
                            if verbose:
                                print(f"[Filtered: LinkerLength] {canonical}")
                            continue

                    tanimoto_val: float | None = None
                    if ref_fp is not None and fp_gen is not None:
                        tanimoto_val = float(DataStructs.TanimotoSimilarity(ref_fp, fp_gen.GetFingerprint(mol)))
                        if min_tanimoto is not None and tanimoto_val < (float(min_tanimoto) - 1e-12):
                            seen_set.add(canonical)
                            funnel["filtered"] += 1
                            rejected["MinTanimoto"] = rejected.get("MinTanimoto", 0) + 1
                            if verbose:
                                print(f"[Filtered: MinTanimoto={tanimoto_val:.3f}] {canonical}")
                            continue

                    # Compute only rule-required descriptors during gating, then reuse them in batch descriptors
                    desc_cache: dict[str, Any] = {}
                    if apply_filters:
                        ok, failed = passes_filters(mol, self.filters, desc_out=desc_cache)
                        if not ok:
                            seen_set.add(canonical)
                            funnel["filtered"] += 1
                            rejected[failed] = rejected.get(failed, 0) + 1
                            if verbose:
                                print(f"[Filtered: {failed}] {canonical}")
                            continue

                    seen_set.add(canonical)
                    batch_kept.append((canonical, mol, desc_cache, tanimoto_val))
                    if verbose:
                        print(f"[Success] {canonical}")

            if not batch_kept:
                return

            if not compute_descriptors:
                for canonical, mol, _, tan_val in batch_kept:
                    row_dict: dict[str, Any] = {"smiles": canonical}
                    if tan_val is not None:
                        row_dict["tanimoto"] = tan_val
                    rows.append(row_dict)
                    added_mols.append(mol)
            elif use_batch_descriptors:
                desc_list = calculate_descriptors_batch(
                    [m for _, m, _, _ in batch_kept],
                    precomputed=[dc for _, _, dc, _ in batch_kept],
                )
                for (canonical, mol, _, _), desc_dict in zip(batch_kept, desc_list):
                    rows.append({"smiles": canonical, **desc_dict, **filter_flags})
                    added_mols.append(mol)
            else:
                for canonical, mol, desc_cache, _ in batch_kept:
                    rows.append(self._row(canonical, mol, precomputed=desc_cache))
                    added_mols.append(mol)

            n_added = len(batch_kept)
            funnel["kept"] += n_added
            if cur_label is not None:
                prompt_hits[cur_label] = prompt_hits.get(cur_label, 0) + n_added
            active_pbar.update(n_added)

        own_pbar = pbar is None
        active_pbar = tqdm(total=n_mols, desc=desc, disable=verbose) if own_pbar else pbar
        try:
            with ThreadPoolExecutor(max_workers=1) as executor:
                pending_future: Future[None] | None = None
                committed_rows = 0
                while committed_rows < n_mols and attempts < eff_max_attempts:
                    spec_idx = attempts % len(prompt_specs)
                    cur_prompt_ids, cur_prefix = prompt_specs[spec_idx]
                    cur_label = prompt_labels[spec_idx] if prompt_labels else None
                    attempts += 1
                    raw_batch, finished_flags = self._generate_batch(
                        eff_batch_size,
                        temp,
                        prompt_ids=cur_prompt_ids,
                        return_finished=True,
                    )
                    generated_total += len(raw_batch)

                    if pending_future is not None:
                        pending_future.result()
                        pending_future = None
                        committed_rows = len(rows)

                    if committed_rows >= n_mols:
                        break

                    if committed_rows + len(raw_batch) < n_mols and attempts < eff_max_attempts:
                        pending_future = executor.submit(
                            _process_batch, raw_batch, finished_flags, cur_prefix, cur_label
                        )
                    else:
                        _process_batch(raw_batch, finished_flags, cur_prefix, cur_label)
                        committed_rows = len(rows)

                if pending_future is not None:
                    pending_future.result()
        finally:
            if own_pbar:
                active_pbar.close()

        elapsed = time.perf_counter() - t0
        funnel["generated"] = generated_total

        if print_summary:
            self.last_generation_report = self._finalize_generation_summary(
                task=summary_task,
                n_requested=n_mols,
                attempts=attempts,
                elapsed_s=elapsed,
                funnel=funnel,
                rejected=rejected,
                added_rows=rows,
                added_mols=added_mols,
                query_smiles=query_smiles,
                frag_smiles=frag_smiles,
                frag_heavy_atoms=frag_heavy_atoms,
                prompt_hits=prompt_hits if len(prompt_hits) > 1 else None,
            )
        if stats_out is not None:
            stats_out.update(funnel)
        return rows

    @staticmethod
    def _summarize_numeric(values: Sequence[Any]) -> tuple[float, float | None] | None:
        nums = [
            float(v)
            for v in values
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
        ]
        if not nums:
            return None
        arr = np.asarray(nums, dtype=np.float64)
        return float(arr.mean()), (float(arr.std(ddof=1)) if arr.size >= 2 else None)

    def _finalize_generation_summary(
            self,
            *,
            task: str,
            n_requested: int,
            attempts: int,
            elapsed_s: float,
            funnel: dict[str, int],
            rejected: dict[str, int],
            added_rows: list[dict[str, Any]],
            added_mols: list[Chem.Mol],
            query_smiles: str | None = None,
            frag_smiles: tuple[str, str] | None = None,
            frag_heavy_atoms: int | None = None,
            prompt_hits: dict[str, int] | None = None,
    ) -> dict[str, Any]:
        """Compute, store (self.last_generation_report), and print a compact generation summary."""
        kept = len(added_mols)
        mols_per_sec = kept / elapsed_s if elapsed_s > 0 else 0.0

        mean_pair_t: float | None = None
        int_div1: float | None = None
        unique_scaffolds: int | None = None
        if kept > 0:
            from molbakery.decoys import (
                _compute_internal_decoy_diversity,
                _compute_morgan_fingerprints,
                _compute_murcko_scaffolds,
                _pack_fingerprints,
            )

            if kept >= 2:
                fps_packed = _pack_fingerprints(_compute_morgan_fingerprints(added_mols, radius=2, nbits=2048))
                mean_pair_t, _ = _compute_internal_decoy_diversity(fps_packed, nbits=2048)
                if mean_pair_t is not None:
                    int_div1 = 1.0 - mean_pair_t
            if task == "bake":
                scafs = _compute_murcko_scaffolds(added_mols)
                unique_scaffolds = len({s for s in scafs if s})
        elif task == "bake":
            unique_scaffolds = 0

        prop_keys = ("MW", "LogP", "QED", "SA_Score")
        prop_stats: dict[str, dict[str, float | None]] = {}
        for key in prop_keys:
            stat = self._summarize_numeric([r.get(key) for r in added_rows])
            if stat is not None:
                prop_stats[key] = {"mean": stat[0], "sd": stat[1]}

        report: dict[str, Any] = {
            "task": task,
            "n_requested": n_requested,
            "attempts": attempts,
            "elapsed_s": elapsed_s,
            "mols_per_sec": mols_per_sec,
            "funnel": dict(funnel),
            "rejected": dict(rejected),
            "int_div1": int_div1,
            "mean_pairwise_tanimoto": mean_pair_t,
            "unique_scaffolds": unique_scaffolds,
            "properties": prop_stats,
        }

        title = {"bake": "Bake Summary", "decorate": "Decorate Summary", "assemble": "Assemble Summary"}.get(
            task, "Generation Summary"
        )
        shortfall = f" [Shortfall after {attempts} attempts]" if 0 < kept < n_requested else ""
        print(f"\n[{title}] Kept {kept}/{n_requested} unique molecules{shortfall}")

        drop_order = (
            ("incomplete", "Incomplete"),
            ("empty", "Empty"),
            ("invalid", "Invalid"),
            ("disconnected", "Disconnected"),
            ("dummy", "Dummy"),
            ("acyclic", "Acyclic"),
            ("duplicate", "Duplicate"),
            ("filtered", "Filtered"),
        )
        drops = [f"{label}={funnel[key]}" for key, label in drop_order if funnel.get(key, 0) > 0]
        drop_text = ", ".join(drops) if drops else "None"
        print(f"  Dropped        : {drop_text} (from {funnel['evaluated']} evaluated)")
        if rejected:
            print("  Filters        : " + ", ".join(f"{k} {v}" for k, v in rejected.items()))

        if task == "decorate" and query_smiles is not None and kept > 0:
            core_q, core_mw, core_logp, _ = _prep_core_query(query_smiles)
            preserved = sum(1 for m in added_mols if core_q is not None and m.HasSubstructMatch(core_q))
            dmw = (
                self._summarize_numeric(
                    [r["MW"] - core_mw for r in added_rows if isinstance(r.get("MW"), (int, float))])
                if core_mw is not None
                else None
            )
            dlogp = (
                self._summarize_numeric(
                    [r["LogP"] - core_logp for r in added_rows if isinstance(r.get("LogP"), (int, float))]
                )
                if core_logp is not None
                else None
            )
            report["core_preserved"] = preserved
            report["delta_mw"] = None if dmw is None else {"mean": dmw[0], "sd": dmw[1]}
            report["delta_logp"] = None if dlogp is None else {"mean": dlogp[0], "sd": dlogp[1]}

            parts = [f"Preserved {preserved}/{kept} ({preserved / kept * 100:.1f}%)"]
            if dmw is not None:
                parts.append(
                    f"Added MW {dmw[0]:+.1f}" + (f"±{dmw[1]:.1f}" if dmw[1] is not None else "")
                )
            if dlogp is not None:
                parts.append(
                    f"Added LogP {dlogp[0]:+.2f}" + (f"±{dlogp[1]:.2f}" if dlogp[1] is not None else "")
                )
            print("  Scaffold       : " + " | ".join(parts))

        if task == "assemble" and frag_smiles is not None and kept > 0:
            qa, _, _, ra = _prep_core_query(frag_smiles[0])
            qb, _, _, rb = _prep_core_query(frag_smiles[1])
            same_core = (
                    qa is not None
                    and qb is not None
                    and (
                            frag_smiles[0] == frag_smiles[1]
                            or Chem.MolToSmiles(qa, canonical=True) == Chem.MolToSmiles(qb, canonical=True)
                    )
            )

            def _preserves_both(m: Chem.Mol) -> bool:
                if qa is None or qb is None:
                    return False
                if same_core:
                    # Homodimer linking: require at least two atom-disjoint matches of the core fragment
                    matches = m.GetSubstructMatches(qa, uniquify=True)
                    if len(matches) < 2:
                        return False
                    match_sets = [frozenset(match) for match in matches]
                    return any(
                        s1.isdisjoint(s2)
                        for idx_a, s1 in enumerate(match_sets)
                        for s2 in match_sets[idx_a + 1:]
                    )
                return m.HasSubstructMatch(qa) and m.HasSubstructMatch(qb)

            preserved = sum(1 for m in added_mols if _preserves_both(m))
            report["fragments_preserved"] = preserved
            parts = [f"Preserved {preserved}/{kept} ({preserved / kept * 100:.1f}%)"]
            if frag_heavy_atoms is not None:
                l_counts = [int(m.GetNumHeavyAtoms() - frag_heavy_atoms) for m in added_mols]
                l_arr = np.asarray(l_counts, dtype=np.int64)
                cyclic_pct = float(
                    sum(1 for m in added_mols if m.GetRingInfo().NumRings() > (ra + rb)) / kept * 100.0
                )
                report["linker_atoms"] = {
                    "min": int(l_arr.min()),
                    "median": float(np.median(l_arr)),
                    "max": int(l_arr.max()),
                }
                report["cyclic_linker_rate"] = cyclic_pct / 100.0
                parts.append(
                    f"Linker heavy atoms: min={int(l_arr.min())}, med={float(np.median(l_arr)):.1f}, "
                    f"max={int(l_arr.max())}"
                )
                parts.append(f"Cyclic linkers={cyclic_pct:.1f}%")
            print("  Fragments      : " + " | ".join(parts))
            if prompt_hits:
                report["variant_hits"] = dict(prompt_hits)
                print("  Variants       : " + ", ".join(f"{k}={v}" for k, v in prompt_hits.items()))

        if kept > 0:
            div_str = (
                f"IntDiv1={int_div1:.3f} (mean pair T={mean_pair_t:.3f})"
                if int_div1 is not None
                else "N/A (<2 mols)"
            )
            if unique_scaffolds is not None:
                div_str += f" | Unique scaffolds={unique_scaffolds}"
            print(f"  Diversity      : {div_str}")

            prop_parts = []
            for label, key, fmt in (("MW", "MW", ".1f"), ("LogP", "LogP", ".2f"), ("QED", "QED", ".2f"),
                                    ("SA_Score", "SA_Score", ".2f")):
                st = prop_stats.get(key)
                if st is not None:
                    s = f"{label} {st['mean']:{fmt}}"
                    if st["sd"] is not None:
                        s += f"±{st['sd']:{fmt}}"
                    prop_parts.append(s)
            if prop_parts:
                print("  Avg Properties : " + " | ".join(prop_parts))

        return report

    # generate a bunch of molecules to SAFE, split, and only keep rings
    def bake(self, n_mols: int = 5, max_attempts: int = 100, batch_size: int = 128, temp: float = 0.7,
             verbose: bool = False):
        """
        Randomly bake computationally valid molecules. Generated molecules will have at least 1 ring structure.
        :param n_mols: int
            The number of molecules to bake.
        :param batch_size: int
            Set the number of molecules to generate and predict in parallel.
        :param max_attempts: int
            How many batches to generate before giving up. Each batch tries batch_size molecules,
            so this caps retries, not molecule length. Returns whatever it found if it runs out.
        :param temp: float
            Set the randomness of generation. Low temperature means more probable predictions.
        :param verbose: bool
            Output status strings during generation.
        :return: pd.DataFrame
            One row per molecule returned: smiles, the descriptors, and one True column per filter.
            Schema-preserving empty DataFrame when nothing passed.
        """
        rows = self._generate_candidates(
            n_mols=n_mols,
            max_attempts=max_attempts,
            batch_size=batch_size,
            temp=temp,
            verbose=verbose,
            desc="Generating molecules",
            require_ring=True,
            summary_task="bake",
        )
        return self._to_frame(rows, warn_empty=(n_mols > 0))

    def metrics(self, n: int = 1000, batch_size: int = 128, temp: float = 0.7):
        """
        Used only for looking at a trained model metrics. Measures how often the model builds a valid molecule as
        follows: one pass, no retries, no deduplication. It will then report the results as a dictionary.
        :param n: int
            Molecules to generate. The error on a percentage is roughly sqrt(p(1-p)/n):
            ~1% at n=1000, ~4% at n=100. Rounded up to a whole number of batches (batch size capped at n).
        :param batch_size: int
            Set the number of molecules to generate and predict in parallel.
        :param temp: float
            Set the randomness of generation. Keep it fixed when comparing checkpoints;
            temp=1.0 measures the raw learned distribution, lower values flatter the model.
        :return: dict
            Never filtered. Use bake() to generate molecules.
        """
        self._require_loaded()
        n = _validate_non_negative_int(n, "n")
        batch_size = _validate_positive_int(batch_size, "batch_size")
        temp = _validate_temp(temp)
        counts = {"generated": 0, "decoded": 0, "connected": 0, "valid": 0, "with_ring": 0}
        seen_smiles = set()

        eff_batch_size = min(batch_size, n) if n > 0 else batch_size
        n_batches = math.ceil(n / eff_batch_size) if n > 0 else 0
        total_target = n_batches * eff_batch_size

        def _process_metrics_batch(raw_batch: list[str], finished_flags: list[bool]) -> None:
            with rdBase.BlockLogs():
                for raw_string, finished in zip(raw_batch, finished_flags):
                    counts["generated"] += 1

                    if not finished:
                        continue

                    mol = _decode_safe_mol(raw_string, _mute_logs=False)
                    if mol is None or mol.GetNumAtoms() == 0:
                        continue
                    counts["decoded"] += 1

                    # multiple fragments mean the SAFE string never joined into one molecule
                    if "." in raw_string and len(Chem.GetMolFrags(mol)) != 1:
                        continue
                    counts["connected"] += 1

                    if any(a.GetAtomicNum() == 0 for a in mol.GetAtoms()):
                        continue
                    counts["valid"] += 1

                    if mol.GetRingInfo().NumRings() > 0:
                        counts["with_ring"] += 1
                    seen_smiles.add(Chem.MolToSmiles(mol, canonical=True))
            pbar.update(len(raw_batch))

        pbar = tqdm(total=total_target, desc="Measuring")
        try:
            with ThreadPoolExecutor(max_workers=1) as executor:
                pending_future: Future[None] | None = None
                for b_idx in range(n_batches):
                    raw_batch, finished_flags = self._generate_batch(eff_batch_size, temp, return_finished=True)
                    if pending_future is not None:
                        pending_future.result()
                        pending_future = None
                    if b_idx + 1 < n_batches:
                        pending_future = executor.submit(_process_metrics_batch, raw_batch, finished_flags)
                    else:
                        _process_metrics_batch(raw_batch, finished_flags)
                if pending_future is not None:
                    pending_future.result()
        finally:
            pbar.close()

        counts["unique"] = len(seen_smiles)
        total, valid = counts["generated"], counts["valid"]

        def pct(key, denominator):
            return f"{counts[key] / denominator * 100:5.1f}%" if denominator else "    -"

        print(f"\ngenerated   {total:6}")
        print(f"decoded     {counts['decoded']:6}  {pct('decoded', total)}")
        print(f"connected   {counts['connected']:6}  {pct('connected', total)}")
        print(f"valid       {counts['valid']:6}  {pct('valid', total)}  <- validity")
        print(f"  with ring {counts['with_ring']:6}  {pct('with_ring', total)}  (what bake() keeps)")
        print(f"unique      {counts['unique']:6}  {pct('unique', valid)}  of valid")
        return counts

    def decorate(
            self,
            query: str,
            n_mols: int = 5,
            max_attempts: int = 100,
            batch_size: int = 128,
            temp: float = 0.7,
            verbose: bool = False,
    ):
        """
        Decorate input scaffold with batched KV-cached generation.
        :param query: str
            The input SMILES string with wildcard(s) (`*`) to decorate.
        :param n_mols: int
            Total number of molecules to output.
        :param max_attempts: int
            Maximum number of batches to generate before giving up (matches bake()).
        :param batch_size: int
            Number of completions to generate in parallel per batch (matches bake()).
        :param temp: float
            Set the randomness of generation. Low temperature means more probable predictions.
        :param verbose: bool
            Output status strings during generation.
        :return: pd.DataFrame
            One row per molecule returned: smiles, the descriptors, and one True column per filter.
        """
        self._require_loaded()
        self._ensure_tokenizer()
        safe_prompt_str, target_nums = self._prep_safe_prompt(query, 1)

        if verbose:
            print(f"Prompt: '{safe_prompt_str}' | Connecting at Point: {', '.join(target_nums)}")

        prompt_ids = [self._start_id] + self.tokenizer.encode(safe_prompt_str).ids
        rows = self._generate_candidates(
            n_mols=n_mols,
            max_attempts=max_attempts,
            batch_size=batch_size,
            temp=temp,
            verbose=verbose,
            desc="Generating Decorations",
            prompt_ids=prompt_ids,
            safe_prefix=safe_prompt_str,
            summary_task="decorate",
            query_smiles=query,
        )
        return self._to_frame(rows, warn_empty=(n_mols > 0))

    @staticmethod
    def _ring_numbers(smiles: str) -> set[int]:
        """Extract SMILES ring-closure numbers outside [...] atom brackets (supports %NN)."""
        stripped = re.sub(r"\[[^\]]*\]", "", smiles)
        nums = {int(m) for m in re.findall(r"%(\d{2})", stripped)}
        stripped_no_pct = re.sub(r"%\d{2}", "", stripped)
        nums.update(int(d) for d in re.findall(r"\d", stripped_no_pct))
        return nums

    @staticmethod
    def _format_ring_num(num: int) -> str:
        """Format a SMILES/SAFE ring-closure number (%NN for >= 10)."""
        if num >= 100:
            raise ValueError(f"Ring closure number {num} exceeds SMILES limit (99).")
        return f"%{num}" if num >= 10 else str(num)

    @staticmethod
    def _reroot_with_wildcards(smiles_with_wildcard: str) -> tuple[str, int]:
        """
        Validate a single-fragment wildcard SMILES, normalize dummy atom properties ([*:1], [*H], [1*] -> *),
        re-root at a non-wildcard neighbor of the first dummy atom, and return (rerooted_smi, heavy_atom_count).
        """
        if not isinstance(smiles_with_wildcard, str) or not smiles_with_wildcard.strip():
            raise ValueError(f"Invalid SMILES: {smiles_with_wildcard!r}")
        mol = Chem.MolFromSmiles(smiles_with_wildcard)
        if mol is None or mol.GetNumAtoms() == 0:
            raise ValueError(f"Invalid SMILES: {smiles_with_wildcard}")
        if len(Chem.GetMolFrags(mol)) > 1:
            raise ValueError(f"Disconnected SMILES not supported: {smiles_with_wildcard}")

        dummy_atoms = [atom for atom in mol.GetAtoms() if atom.GetAtomicNum() == 0]
        if not dummy_atoms:
            raise ValueError("No wildcard found!")

        root_atom = None
        for dummy in dummy_atoms:
            if dummy.GetDegree() != 1:
                raise ValueError(
                    f"Wildcard atom must have degree 1, got degree {dummy.GetDegree()} in {smiles_with_wildcard}"
                )
            nbr = dummy.GetNeighbors()[0]
            if nbr.GetAtomicNum() == 0:
                raise ValueError("Wildcard has no non-wildcard neighboring atoms!")
            if root_atom is None:
                root_atom = nbr.GetIdx()

        # Clear isotope / atom-map / explicit H / charge on dummy atoms only so MolToSmiles emits plain '*'
        # without altering isotopes or stereochemistry on real atoms (e.g., [19F]c1ccccc1*).
        rw = Chem.RWMol(mol)
        for atom in rw.GetAtoms():
            if atom.GetAtomicNum() == 0:
                atom.SetIsotope(0)
                atom.SetAtomMapNum(0)
                atom.SetNumExplicitHs(0)
                atom.SetNoImplicit(False)
                atom.SetFormalCharge(0)

        clean_mol = rw.GetMol()
        # Root canonically at the non-dummy neighbor of the first wildcard: matches safe.encode(..., canonical=True)
        # (e.g. 'c19ccncc1', 'c19ccccc1', 'N9S(=O)(=O)c1ccc2...'), never starts with a digit, and avoids
        # non-canonical ')<digit>' attachment patterns emitted by canonical=False.
        rerooted_smi = Chem.MolToSmiles(clean_mol, rootedAtAtom=root_atom, canonical=True)

        n_heavy = sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() > 1)
        return rerooted_smi, n_heavy

    def _substitute_wildcards(self, rerooted_smi: str, start_num: int) -> tuple[str, list[str], int]:
        """Replace dummy wildcards in a re-rooted SMILES with incrementing SAFE closure numbers."""
        counter = [start_num]
        target_nums: list[int] = []

        def replace_with_increment(match):
            current_val = counter[0]
            target_nums.append(current_val)
            counter[0] += 1
            bond = match.group(1) or ""
            return f"{bond}{self._format_ring_num(current_val)}"

        # Capture optional bond inside parens so e.g. C(C)(=*)C -> C(C)=2C and any bracketed dummy -> 2
        pattern = r"\(([=#\-/\\]?)(?:\[[^\]]*\*[^\]]*\]|\*)\)|(?:\[[^\]]*\*[^\]]*\]|\*)"
        safe_part = re.sub(pattern, replace_with_increment, rerooted_smi)
        return f"{safe_part}.", [self._format_ring_num(n) for n in target_nums], counter[0]

    def _prep_safe_prompt(self, smiles_with_wildcard: str, max_digit: int) -> tuple[str, list[str]]:
        """
        Prepare a wildcard SMILES string into a SAFE fragment prompt ending with '.'.
        Replaces wildcard(s) with ring-closure attachment numbers strictly above existing rings.
        :return: tuple[str, list[str]]
        """
        smi, _ = self._reroot_with_wildcards(smiles_with_wildcard)
        existing_rings = self._ring_numbers(smi)
        high_num = max(max_digit, max(existing_rings) + 1) if existing_rings else max_digit
        prompt, targets, _ = self._substitute_wildcards(smi, high_num)
        return prompt, targets

    def assemble(
            self,
            frag_a: str,
            frag_b: str,
            n_mols: int = 5,
            max_attempts: int = 100,
            batch_size: int = 128,
            temp: float = 0.7,
            min_linker_atoms: int | None = None,
            max_linker_atoms: int | None = None,
            verbose: bool = False,
    ):
        """
        Generate a linker between two fragments with wildcards using batched KV-cached generation.
        :param frag_a: str
            Fragment A to be linked.
        :param frag_b: str
            Fragment B to be linked.
        :param n_mols: int
            The number of linked molecules to be generated.
        :param max_attempts: int
            Maximum number of batches to generate before giving up (matches bake()).
        :param batch_size: int
            Number of completions to generate in parallel per batch (matches bake()).
        :param temp: float
            Set the randomness of generation. Low temperature means more probable predictions.
        :param min_linker_atoms: int | None
            Optional minimum number of heavy atoms added by the linker (None disables the lower bound).
        :param max_linker_atoms: int | None
            Optional maximum number of heavy atoms added by the linker (None disables the upper bound).
        :param verbose: bool
            Output status strings during generation.
        :return: pd.DataFrame
            One row per molecule returned: smiles, the descriptors, and one True column per filter.
            Schema-preserving empty DataFrame when nothing passed.
        """
        self._require_loaded()
        self._ensure_tokenizer()

        if min_linker_atoms is not None:
            min_linker_atoms = _validate_non_negative_int(min_linker_atoms, "min_linker_atoms")
        if max_linker_atoms is not None:
            max_linker_atoms = _validate_non_negative_int(max_linker_atoms, "max_linker_atoms")
        if (
                min_linker_atoms is not None
                and max_linker_atoms is not None
                and min_linker_atoms > max_linker_atoms
        ):
            raise ValueError(
                f"min_linker_atoms ({min_linker_atoms}) cannot exceed max_linker_atoms ({max_linker_atoms})"
            )

        prompt_variants, frag_heavy_atoms = self._prep_linker_prompt_variants(
            frag_a,
            frag_b,
            prefer_multi_fragment=(min_linker_atoms is not None and min_linker_atoms >= 3),
            rotate=self._is_native_model(),
        )

        if verbose:
            first_prompt, first_targets = prompt_variants[0]
            print(
                f"Linker Prompt: '{first_prompt}' | Connecting at Point(s): {', '.join(first_targets)}"
                + (f" (+{len(prompt_variants) - 1} rotated digit variants)" if len(prompt_variants) > 1 else "")
            )

        min_heavy = None if min_linker_atoms is None else frag_heavy_atoms + min_linker_atoms
        max_heavy = None if max_linker_atoms is None else frag_heavy_atoms + max_linker_atoms
        prompt_specs = [
            ([self._start_id] + self.tokenizer.encode(p_str).ids, p_str)
            for p_str, _ in prompt_variants
        ]
        prompt_labels = [f"({','.join(targets)})" for _, targets in prompt_variants]
        rows = self._generate_candidates(
            n_mols=n_mols,
            max_attempts=max_attempts,
            batch_size=batch_size,
            temp=temp,
            verbose=verbose,
            desc="Generating Linkers",
            prompt_specs=prompt_specs,
            min_heavy_atoms=min_heavy,
            max_heavy_atoms=max_heavy,
            summary_task="assemble",
            prompt_labels=prompt_labels,
            frag_smiles=(frag_a, frag_b),
            frag_heavy_atoms=frag_heavy_atoms,
        )
        return self._to_frame(rows, warn_empty=(n_mols > 0))

    def _sample_smiles_chunk(
            self,
            n_mols: int,
            batch_size: int = 128,
            temp: float = 1.0,
            max_attempts: int | None = None,
            seen_smiles: set[str] | None = None,
            uncharge: bool = True,
            verbose: bool = False,
            pbar: Any = None,
    ) -> tuple[list[str], list[Chem.Mol], int]:
        """
        Lightweight raw sampler built directly on _generate_batch() for decoy pool generation.
        Bypasses bake()'s ring requirement, self.filters (PAINS/Ro5), and per-row descriptor
        computation so candidate pools stay fast and unbiased.
        :param n_mols: int
            Target number of unique standardized molecules to sample in this chunk.
        :param batch_size: int
            Number of molecules to generate in parallel per decoding batch.
        :param temp: float
            Sampling temperature controlling diversity.
        :param max_attempts: int | None
            Optional maximum number of batches before stopping; None scales with n_mols.
        :param seen_smiles: set[str] | None
            Optional mutable set of canonical SMILES already collected across earlier chunks.
        :param uncharge: bool
            Whether to neutralize ionizable functional groups during 2D standardization.
        :param verbose: bool
            Show a tqdm progress bar during raw sampling.
        :param pbar: tqdm | None
            Optional caller-owned progress bar to update across chunks instead of creating a new one.
        :return: tuple[list[str], list[Chem.Mol], int]
            (canonical_smiles_list, standardized_mols_list, total_raw_generated).
        """
        from molbakery.decoys import _standardize_mol_2d

        self._require_loaded()
        n_mols = _validate_non_negative_int(n_mols, "n_mols")
        batch_size = _validate_positive_int(batch_size, "batch_size")
        temp = _validate_temp(temp)
        self._ensure_tokenizer()

        is_native = self._is_native_model()
        eff_batch_size = 1 if (temp == 0 and is_native) else _effective_batch_size(batch_size, n_mols)

        if max_attempts is None:
            max_attempts = max(10, math.ceil(n_mols / eff_batch_size) * 10) if n_mols > 0 else 0
        else:
            max_attempts = _validate_non_negative_int(max_attempts, "max_attempts")

        if n_mols == 0 or max_attempts == 0:
            return [], [], 0

        eff_max_attempts = 1 if (temp == 0 and is_native) else max_attempts

        seen = set() if seen_smiles is None else seen_smiles
        smiles_out: list[str] = []
        mols_out: list[Chem.Mol] = []
        attempts = 0
        generated_total = 0

        def _process_chunk_batch(raw_batch: list[str], finished_flags: list[bool]) -> None:
            added = 0
            with rdBase.BlockLogs():
                for raw_string, finished in zip(raw_batch, finished_flags):
                    if len(smiles_out) >= n_mols:
                        break
                    if not finished or not raw_string:
                        continue
                    mol = _decode_safe_mol(raw_string, _mute_logs=False)
                    if mol is None or mol.GetNumAtoms() == 0:
                        continue
                    if "." in raw_string and len(Chem.GetMolFrags(mol)) != 1:
                        continue

                    std = _standardize_mol_2d(
                        mol,
                        uncharge=uncharge,
                        _single_fragment=True,
                        _already_sanitized=True,
                    )
                    if std is None:
                        continue
                    canonical, std_mol = std
                    if canonical in seen:
                        continue

                    seen.add(canonical)
                    smiles_out.append(canonical)
                    mols_out.append(std_mol)
                    added += 1
            if added:
                active_pbar.update(added)

        owns_pbar = pbar is None
        active_pbar = tqdm(total=n_mols, desc="Generating Decoy Pool", disable=not verbose) if owns_pbar else pbar
        try:
            with ThreadPoolExecutor(max_workers=1) as executor:
                pending_future: Future[None] | None = None
                committed_count = 0
                while committed_count < n_mols and attempts < eff_max_attempts:
                    attempts += 1
                    raw_batch, finished_flags = self._generate_batch(
                        eff_batch_size, temp, return_finished=True
                    )
                    generated_total += len(raw_batch)

                    if pending_future is not None:
                        pending_future.result()
                        pending_future = None
                        committed_count = len(smiles_out)

                    if committed_count >= n_mols:
                        break

                    if committed_count + len(raw_batch) < n_mols and attempts < eff_max_attempts:
                        pending_future = executor.submit(_process_chunk_batch, raw_batch, finished_flags)
                    else:
                        _process_chunk_batch(raw_batch, finished_flags)
                        committed_count = len(smiles_out)

                if pending_future is not None:
                    pending_future.result()
        finally:
            if owns_pbar:
                active_pbar.close()

        return smiles_out, mols_out, generated_total

    def char(
            self,
            actives: str | Path | Sequence[str] | set[str] | pd.Series | pd.DataFrame,
            n_decoys: int = 50,
            max_tanimoto: float = 0.25,
            fp_radius: int = 2,
            fp_bits: int = 2048,
            match_props: Sequence[str] | None = None,
            include_sa: bool = True,
            property_windows: dict[str, float] | None = None,
            exclude_scaffolds: bool = True,
            exclude_smiles: str | Path | Sequence[str] | set[str] | pd.Series | pd.DataFrame | None = None,
            diversity_cutoff: float | None = 0.6,
            pool: _DecoyPool | str | Path | Sequence[str] | set[str] | pd.Series | pd.DataFrame | None = None,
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
    ) -> pd.DataFrame:
        """
        Generate 2D property-matched, structurally dissimilar decoys for a set of active ligands.
        Always run char() with pretrained base weights, never from the target-fine-tuned
        weights. The method ignores self.filters and omits structural alert columns from the returned DataFrame
        so actives and decoys stay unbiased (Active vs. Decoy PAINS rates are reported as a diagnostic
        on self.last_decoy_report.metrics). Passing a pre-generated pool works without calling load_model()
        unless top_up=True.
        :param actives: str | Path | Sequence[str] | set[str] | pd.Series | pd.DataFrame
            Active molecules only, as list/Series/DataFrame of SMILES or .csv/.tsv/.smi/.txt path.
        :param n_decoys: int
            Target number of unique decoys to generate per active molecule.
        :param max_tanimoto: float
            Maximum allowed nearest-active Morgan Tanimoto similarity across all actives.
        :param fp_radius: int
            Morgan fingerprint radius (2 = ECFP4 default, 3 = ECFP6).
        :param fp_bits: int
            Morgan fingerprint length in bits (default 2048).
        :param match_props: Sequence[str] | None
            Custom list of property names from decoys.ALL_DECOY_PROPS to match; None uses the
            7-property default (MW, LogP, RotatableBonds, HBA, HBD, FormalCharge, SA_Score) or
            the 6 base properties when include_sa=False.
        :param include_sa: bool
            Whether to include SA_Score in the default match_props when match_props is None.
        :param property_windows: dict[str, float] | None
            Optional per-property base half-window overrides.
        :param exclude_scaffolds: bool
            When True, exclude candidates sharing any non-empty Bemis-Murcko scaffold with an active.
        :param exclude_smiles: str | Path | Sequence[str] | set[str] | pd.Series | pd.DataFrame | None
            Optional extra SMILES (e.g. weak binders or training molecules) to exclude from decoys.
        :param diversity_cutoff: float | None
            Tanimoto similarity cutoff for Butina decoy-decoy diversity clustering (default 0.6);
            pass None to skip clustering.
        :param pool: str | Path | Sequence[str] | set[str] | pd.Series | pd.DataFrame | None
            Optional pre-generated pool (.parquet path, DataFrame, or SMILES list/file);
            when None, samples candidate chunks live from the loaded base model up to pool_size.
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
            Whether to neutralize ionizable functional groups during 2D standardization.
        :param num_threads: int
            Thread count for RDKit descriptor and fingerprint computation (0 = all hardware threads).
        :param output_dir: str | Path | None
            Optional directory to export Generated_decoys.csv, Decoys_analysis.csv, and Decoys_setting.csv.
        :param verbose: bool
            Print progress bars and final decoy audit summary.
        :param gpu: bool
            Use GPU acceleration (MLX GPU or PyTorch CUDA/MPS for similarity; mlx-mol-cluster for clustering)
            when True and available; pass False to force the NumPy / RDKit CPU fallback.
        :return: pd.DataFrame
            One row per selected decoy containing smiles, query_idx, query_smiles, 2D descriptors,
            MaxActiveTanimoto, MaxActiveFCFP4, property_distance, widening_factor, scaffold, and
            cluster_id (when clustered). Full audit details are stored on self.last_decoy_report.
        """
        from molbakery.decoys import _generate_decoys

        needs_live = (pool is None) or bool(top_up)
        if needs_live:
            self._require_loaded()

        preferred_backend = self.backend
        if preferred_backend is None and self._requested_backend in ("mlx", "torch"):
            preferred_backend = self._requested_backend

        decoys_df, report = _generate_decoys(
            actives=actives,
            model=self if needs_live else None,
            n_decoys=n_decoys,
            max_tanimoto=max_tanimoto,
            fp_radius=fp_radius,
            fp_bits=fp_bits,
            match_props=match_props,
            include_sa=include_sa,
            property_windows=property_windows,
            exclude_scaffolds=exclude_scaffolds,
            exclude_smiles=exclude_smiles,
            diversity_cutoff=diversity_cutoff,
            pool=pool,
            save_pool=save_pool,
            pool_size=pool_size,
            top_up=top_up,
            batch_size=batch_size,
            temp=temp,
            max_widening_steps=max_widening_steps,
            widening_rate=widening_rate,
            seed=seed,
            smiles_col=smiles_col,
            uncharge=uncharge,
            num_threads=num_threads,
            output_dir=output_dir,
            verbose=verbose,
            gpu=gpu,
            backend=preferred_backend,
            device=self.device,
        )
        self.last_decoy_report = report
        return decoys_df

    @staticmethod
    def _slice_safe_for_proof(
            smiles: str,
            *,
            slicer: str = "brics",
            max_attachments: int = 2,
            min_keep_fraction: float = 0.5,
    ) -> list[dict[str, Any]]:
        """
        Encode one molecule with SAFE and build leave-one-fragment-out SAFE prefix prompts.
        Fragments with 1 open attachment digit produce R-group swaps; 2 open digits produce
        linker swaps. Automatically falls back from ``slicer='brics'`` to ``'mmpa'`` when BRICS
        finds no cleavable bonds.
        """
        import safe

        if not isinstance(smiles, str) or not smiles.strip():
            raise ValueError(f"Expected a single valid connected SMILES, got: {smiles!r}")
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or mol.GetNumAtoms() == 0 or len(Chem.GetMolFrags(mol)) > 1:
            raise ValueError(f"Expected a single valid connected SMILES, got: {smiles!r}")

        if not isinstance(slicer, str) or slicer.lower() not in safe.SAFEConverter.SUPPORTED_SLICERS:
            raise ValueError(
                f"Unknown SAFE slicer {slicer!r}; choose from {list(safe.SAFEConverter.SUPPORTED_SLICERS)}."
            )
        slicer_key = slicer.lower()
        total_heavy = mol.GetNumHeavyAtoms()

        def _encode_fragments(slicer_name: str) -> list[str]:
            try:
                encoded = safe.encode(mol, canonical=True, slicer=slicer_name)
            except safe.SAFEFragmentationError:
                return []
            parts = encoded.split(".")
            return parts if len(parts) >= 2 else []

        frags = _encode_fragments(slicer_key)
        if not frags and slicer_key == "brics":
            frags = _encode_fragments("mmpa")
        if not frags:
            return []

        cuts: list[dict[str, Any]] = []
        seen_prefixes: set[str] = set()
        ring_tok_pat = re.compile(r"([=#/\\]?)(%\d{2}|\d)")

        for i, frag in enumerate(frags):
            # Odd-count ring digits inside `frag` are open inter-fragment attachment points;
            # even-count digits are closed internal rings.
            stripped = re.sub(r"\[[^\]]*\]", "", frag)
            counts = Counter(re.findall(r"%\d{2}|\d", stripped))
            open_nums = {tok for tok, c in counts.items() if c % 2 == 1}
            n_att = len(open_nums)
            if n_att == 0 or n_att > max_attachments:
                continue

            parts = re.split(r"(\[[^\]]*\])", frag)
            for p_idx in range(0, len(parts), 2):
                parts[p_idx] = ring_tok_pat.sub(
                    lambda m: f"({m.group(1)}*)" if m.group(2) in open_nums else m.group(0),
                    parts[p_idx],
                )
            frag_mol = Chem.MolFromSmiles("".join(parts))
            if frag_mol is None:
                continue
            frag_heavy = sum(1 for a in frag_mol.GetAtoms() if a.GetAtomicNum() > 1)
            if (total_heavy - frag_heavy) / total_heavy < min_keep_fraction:
                continue

            prefix = ".".join(f for j, f in enumerate(frags) if j != i) + "."
            if prefix in seen_prefixes:
                continue
            seen_prefixes.add(prefix)

            cuts.append(
                {
                    "prefix": prefix,
                    "replaced_fragment": Chem.MolToSmiles(frag_mol, canonical=True),
                    "edit_type": "r_group" if n_att == 1 else "linker",
                    "n_attachments": n_att,
                }
            )
        return cuts

    def proof(
            self,
            smiles: str,
            n_per_cut: int = 64,
            max_attempts: int = 50,
            batch_size: int = 128,
            temp: float = 1.0,
            slicer: str = "brics",
            include_linkers: bool = True,
            min_keep_fraction: float = 0.5,
            tanimoto_cutoff: float = 0.5,
            verbose: bool = False,
    ) -> pd.DataFrame:
        """
        Generate SAFE matched-molecular-pair (MMP) analogs around one query molecule for hit expansion,
        docking sensitivity checks, or counterfactual ML/DL analysis.

        Encodes the SMILES string into a SAFE string and drops one fragment at a time (1-attachment
        R-groups and, when ``include_linkers=True``, 2-attachment internal linkers). The resulting
        SAFE prefix is then completed with the loaded MolBakery model and decoded back to canonical
        SMILES strings. Duplicate analogs, regenerated copies of the query molecule, and analogs
        below ``tanimoto_cutoff`` (ECFP4, 2048-bit) are filtered during generation, and remaining
        analogs are ranked by ECFP4 Tanimoto similarity. All ``self.filters`` (structural alert
        catalogs and property rules) are ignored. Returned analogs are unassayed and not presumed
        inactive or property-matched.

        :param smiles: str
            Single valid connected query molecule SMILES (e.g., an active hit or a predicted
            inactive whose local neighborhood you want to probe).
        :param n_per_cut: int
            Target number of unique valid analogs to generate per SAFE fragment cut.
        :param max_attempts: int
            Maximum number of generation batches per cut before stopping.
        :param batch_size: int
            Number of completions generated in parallel per batch (used uncapped per cut to
            maximize hit rate on harder SAFE cuts).
        :param temp: float
            Sampling temperature (default ``1.0``). Higher temp may give more unique molecules.
        :param slicer: str
            SAFE fragmentation slicer passed to ``safe.encode`` (default ``"brics"``, matching
            MolBakery pretraining, with automatic fallback to ``"mmpa"`` if BRICS finds no cuts;
            also supports ``"mmpa"``, ``"rotatable"``, ``"recap"``, ``"hr"``, ``"attach"``).
        :param include_linkers: bool
            When True (default), swap both 1-attachment R-groups and 2-attachment internal linkers;
            when False, swap 1-attachment terminal R-groups only.
        :param min_keep_fraction: float
            Minimum fraction of the query molecule's heavy atoms that must remain fixed in the
            unmodified SAFE prefix (in ``[0.0, 1.0]``, default ``0.5``) to avoid scaffold hops.
        :param tanimoto_cutoff: float
            Minimum required ECFP4 (Morgan radius 2, 2048-bit) Tanimoto similarity to the query
            molecule (in ``[0.0, 1.0]``, default ``0.5``). Pass ``0.0`` to disable the cutoff.
        :param verbose: bool
            Print per-candidate generation status messages.
        :return: pd.DataFrame
            One row per unique local analog sorted by ``tanimoto`` descending, with columns
            ``smiles``, ``edit_type`` (``"r_group"`` or ``"linker"``), ``replaced_fragment``, and
            ``tanimoto`` (ECFP4 vs. query). Returns a schema-preserving empty DataFrame if no cuts
            or analogs are produced.
        """
        self._require_loaded()
        self._ensure_tokenizer()

        n_per_cut = _validate_non_negative_int(n_per_cut, "n_per_cut")
        max_attempts = _validate_non_negative_int(max_attempts, "max_attempts")
        batch_size = _validate_positive_int(batch_size, "batch_size")
        temp = _validate_temp(temp)
        if (
                isinstance(min_keep_fraction, bool)
                or not isinstance(min_keep_fraction, (int, float))
                or not math.isfinite(min_keep_fraction)
                or not (0.0 <= float(min_keep_fraction) <= 1.0)
        ):
            raise ValueError(f"min_keep_fraction must be a finite number in [0.0, 1.0], got {min_keep_fraction!r}")
        if (
                isinstance(tanimoto_cutoff, bool)
                or not isinstance(tanimoto_cutoff, (int, float))
                or not math.isfinite(tanimoto_cutoff)
                or not (0.0 <= float(tanimoto_cutoff) <= 1.0)
        ):
            raise ValueError(f"min_tanimoto must be a finite number in [0.0, 1.0], got {tanimoto_cutoff!r}")

        if not isinstance(smiles, str) or not smiles.strip():
            raise ValueError(f"Expected a single valid connected SMILES, got: {smiles!r}")
        query_mol = Chem.MolFromSmiles(smiles)
        if query_mol is None or query_mol.GetNumAtoms() == 0 or len(Chem.GetMolFrags(query_mol)) > 1:
            raise ValueError(f"Expected a single valid connected SMILES, got: {smiles!r}")
        query_can = Chem.MolToSmiles(query_mol, canonical=True)

        proof_cols = ["smiles", "edit_type", "replaced_fragment", "tanimoto"]
        cuts = self._slice_safe_for_proof(
            query_can,
            slicer=slicer,
            max_attachments=2 if include_linkers else 1,
            min_keep_fraction=float(min_keep_fraction),
        )
        if not cuts or n_per_cut == 0 or max_attempts == 0:
            return pd.DataFrame(columns=proof_cols)

        cut_prompts = []
        for cut in cuts:
            prompt_ids = [self._start_id] + self.tokenizer.encode(cut["prefix"]).ids
            if len(prompt_ids) < self.context_size:
                cut_prompts.append((cut, prompt_ids))
        if not cut_prompts:
            return pd.DataFrame(columns=proof_cols)

        mfg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
        q_fp = mfg.GetFingerprint(query_mol)
        min_tan = float(tanimoto_cutoff)

        frames: list[pd.DataFrame] = []
        shared_seen: set[str] = set()
        exact_regen_hits = 0
        exact_regen_cuts = 0
        pbar = tqdm(total=len(cut_prompts) * n_per_cut, desc="Proof", disable=verbose)
        try:
            for cut, prompt_ids in cut_prompts:
                cut_stats: dict[str, int] = {}
                rows = self._generate_candidates(
                    n_mols=n_per_cut,
                    max_attempts=max_attempts,
                    batch_size=batch_size,
                    temp=temp,
                    verbose=verbose,
                    desc="Proof",
                    prompt_ids=prompt_ids,
                    safe_prefix=cut["prefix"],
                    summary_task="proof",
                    apply_filters=False,
                    compute_descriptors=False,
                    print_summary=False,
                    cap_batch_size=False,
                    seen=shared_seen,
                    exclude_smiles=query_can,
                    min_tanimoto=min_tan if min_tan > 0.0 else None,
                    ref_fp=q_fp,
                    fp_gen=mfg,
                    stats_out=cut_stats,
                    pbar=pbar,
                )
                hits = cut_stats.get("excluded", 0)
                if hits > 0:
                    exact_regen_hits += hits
                    exact_regen_cuts += 1
                if rows:
                    frames.append(
                        pd.DataFrame(
                            {
                                "smiles": [r["smiles"] for r in rows],
                                "edit_type": cut["edit_type"],
                                "replaced_fragment": cut["replaced_fragment"],
                                "tanimoto": [r["tanimoto"] for r in rows],
                            }
                        )
                    )
        finally:
            pbar.close()

        if exact_regen_hits > 0:
            time_word = "time" if exact_regen_hits == 1 else "times"
            print(
                f"Regenerated query molecule {exact_regen_hits} {time_word} "
                f"across {exact_regen_cuts}/{len(cut_prompts)} cuts and filtered"
            )
        else:
            print("Regenerated query molecule 0 times")

        if not frames:
            return pd.DataFrame(columns=proof_cols)

        out = pd.concat(frames, ignore_index=True)
        return out.sort_values("tanimoto", ascending=False, kind="mergesort").reset_index(drop=True)

    def _prep_linker_prompt_variants(
            self,
            frag1: str,
            frag2: str,
            *,
            prefer_multi_fragment: bool = False,
            rotate: bool = True,
    ) -> tuple[list[tuple[str, list[str]]], int]:
        """
        Build canonical, collision-free SAFE linker prompt(s) across contiguous and gapped attachment-digit
        pairs. In canonically-trained SAFE models, contiguous digits like (3, 4) strongly bias toward 1-2
        atom single-fragment bridges, whereas gapped/elevated pairs like (4, 6), (5, 7), (6, 8) unlock
        diverse multi-fragment and cyclic linkers without retraining.
        """
        smi1, heavy1 = self._reroot_with_wildcards(frag1)
        smi2, heavy2 = self._reroot_with_wildcards(frag2)

        existing = self._ring_numbers(smi1) | self._ring_numbers(smi2)
        base = max(existing) + 1 if existing else 1
        safe_base_1, t_base_1, next_base = self._substitute_wildcards(smi1, base)
        k1 = len(t_base_1)
        safe_base_2, t_base_2, _ = self._substitute_wildcards(smi2, next_base)
        k2 = len(t_base_2)
        base_variant = (f"{safe_base_1}{safe_base_2}", t_base_1 + t_base_2)

        if not rotate:
            return [base_variant], heavy1 + heavy2

        # (shift_1, extra_gap_before_2): (0, 0) is base contiguous e.g. (3, 4);
        # (1, 1) -> (4, 6), (2, 1) -> (5, 7), (3, 1) -> (6, 8), (2, 0) -> (5, 6), (3, 0) -> (6, 7).
        if prefer_multi_fragment:
            schedule = [(1, 1), (2, 1), (2, 0), (3, 0), (3, 1), (0, 0)]
        else:
            schedule = [(0, 0), (1, 1), (2, 1), (2, 0), (3, 0), (3, 1)]

        variants: list[tuple[str, list[str]]] = []
        seen_prompts: set[str] = set()
        for shift1, gap in schedule:
            d1 = base + shift1
            d2 = d1 + k1 + gap
            if d2 + k2 - 1 >= 100:
                continue
            s1, t1, _ = self._substitute_wildcards(smi1, d1)
            s2, t2, _ = self._substitute_wildcards(smi2, d2)
            combined = f"{s1}{s2}"
            if combined not in seen_prompts:
                seen_prompts.add(combined)
                variants.append((combined, t1 + t2))

        return (variants or [base_variant]), heavy1 + heavy2

    def _to_frame(self, rows, *, warn_empty: bool = True):
        """
        Build the result frame, preserving column schema even when empty rather than handing back a
        zero-column DataFrame that breaks downstream df['smiles'] or descriptors.alert(df).
        :param rows: list[dict]
            The _row() dicts collected during generation.
        :param warn_empty: bool
            Whether to print a hint when rows is empty (suppressed when n_mols=0 was explicitly requested).
        :return: pd.DataFrame
        """
        if not rows:
            if warn_empty:
                print("No valid molecules generated! Raise max_attempts, raise temp, or loosen the filter!")
            return pd.DataFrame(columns=["smiles", *DESCRIPTOR_COLUMNS, *self.filters])
        return pd.DataFrame(rows)

    def _row(self, smiles, mol, precomputed=None):
        """
        One result row. The descriptors are computed whether or not filters are set, so the columns
        are the same shape either way, and a caller never has to recompute numbers we just had.
        :return: dict
            smiles + every descriptor + the gate's column. That column is True on every row by
            construction (the gate dropped the rest); it is there to record what a saved CSV was
            filtered by, not to be read as a result. descriptors.alert() adds the columns that vary.
        """
        return {
            "smiles": smiles,
            **calculate_descriptors(mol, precomputed=precomputed),
            **{name: True for name in self.filters},
        }

    def _require_loaded(self):
        """
        Check for loaded model. If not, raise RuntimeError.
        :return:
        """
        if self.model is None:
            raise RuntimeError("Model not loaded — call load_model() first!")


# Sentinel references to unmodified MolBakery methods for fast-path override detection
_DEFAULT_SAMPLE_NEXT_TOKENS = MolBakery._sample_next_tokens
_DEFAULT_ROW = MolBakery._row
