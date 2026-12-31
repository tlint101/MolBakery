![MolBakery-logo](https://raw.githubusercontent.com/tlint101/MolBakery/main/img/MB-logo.png)

[![PyPI](https://img.shields.io/pypi/v/molbakery?style=flat-square&label=MolBakery)](https://pypi.org/project/molbakery/)
[![Python Versions](https://img.shields.io/badge/python-3.12+-blue.svg?logo=python&logoColor=white)](https://pypi.org/project/molbakery/)
[![MLX](https://img.shields.io/badge/MLX-0.31.0+-black?logo=apple&labelColor=gray)](https://github.com/ml-explore/mlx)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2.0+-EE4C2C.svg?style=flat&logo=pytorch)](https://pytorch.org)
[![Tests](https://img.shields.io/github/actions/workflow/status/tlint101/MolBakery/test.yml?style=flat-square&label=tests)](https://github.com/tlint101/MolBakery/actions/workflows/test.yml)

# MolBakery

**Generate molecules, straight from the oven.**

`MolBakery` is a Python program for autoregressive molecular generation using SAFE Transformers. MolBakery supports:

- **De novo generation** (`bake()`) — generate drug-like molecules.
- **Fragment linking** (`assemble()`) — generate a linker between two wildcard fragments.
- **Scaffold decoration** (`decorate()`) — scaffold decoration at arbitrary `*` attachment points.
- **Decoy generation** (`char()`) — generate property-matched decoys.
- **High-Similarity analogs** (`proof()`) - generate high-similarity analogs for model assessment.

MolBakery supports both **MLX** and **PyTorch** using **100% cross-compatible `.safetensors` weights**.

---

## Installation

The project requires Python ≥ 3.12 and is installable using pip installation.

By default, the **package is backend-free**. Users should specify the backend during installation as follows:

| Environment                                      | Command                               | Notes                                                                                                                                                      |
|--------------------------------------------------|---------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Apple Silicon with Linux CUDA 12 support         | `pip install "molbakery[mlx]"`        | Installs MLX and `mlx-mol-cluster` for GPU Taylor-Butina clustering                                                                                        |
| Apple Silicon with Linux CUDA 13 support         | `pip install "molbakery[mlx-cuda13]"` | Installs MLX CUDA 13 and `mlx-mol-cluster`                                                                                                                 |
| PyTorch (Windows / Linux CUDA / macOS MPS / CPU) | `pip install "molbakery[torch]"`      | Installs PyTorch + `safetensors` with **zero `mlx` dependencies**; uses PyTorch for GPU accelerated Taylor-Butina clustering and has optional CPU fallback |
| Both backends                                    | `pip install "molbakery[mlx,torch]"`  | Useful for cross-backend verification                                                                                                                      |

Initial installation of MolBakery without the backend can be done using:

```bash
pip install molbakery
```

---

## Quickstart (Python API)

Examples can also be found in the tutorial directory.

```python
from molbakery import MolBakery, alert

# instatiate MolBakery, set backend, and load model
model = MolBakery(filters="PAINS", backend="auto")
model.load_model(dtype="bfloat16")  # model will be downloaded or filepath to model can be specified

# 1. De novo generation
baked = model.bake(n_mols=10, batch_size=128, temp=0.7)

# 2. Scaffold decoration with wildcard
decorated = model.decorate("c1ccc(C(=O)N*)cc1", n_mols=20, temp=0.7)

# 3. Linker generation (two fragments with wildcard)
linked = model.assemble(
    frag_a="c1ccccc1*",
    frag_b="c1ccncc1*",
    n_mols=20,
    min_linker_atoms=3,
    max_linker_atoms=8,
    temp=0.8,
)

# 4. property-matched decoy generation 
actives = [
    "CC1=C(C=C(C=C1)NC(=O)C2=CC=C(C=C2)CN3CCN(CC3)C)NC4=NC=CC(=N4)C5=CN=CC=C5",  # imatinib
    "COC1=C(C=C2C(=C1)N=CN=C2NC3=CC(=C(C=C3)F)Cl)OCCCN4CCOCC4",  # gefetinib
]
decoys = model.char(
    actives,
    n_decoys=50,
    pool_size=100_000,
    save_pool="decoy_pool.parquet",  # save pool for future use 
)

# 5. high-similarity analogs
gefetinib = "COC1=C(C=C2C(=C1)N=CN=C2NC3=CC(=C(C=C3)F)Cl)OCCCN4CCOCC4"

analogs = cake.proof(gefitinib,
                     n_per_cut=5,
                     batch_size=128,
                     max_attempts=100,
                     temp=1,
                     tanimoto_cutoff=0.5,
                     slicer="brics",  # or "mmpa"
                     include_linkers=True)

# Optional filtering using different structural alerts/property rules
scored = alert(baked, filters=["Ro5", "Veber", "BRENK", "Bredt", "NIBR"])
```

---

## Training CLI

MolBakery provides a unified (MLX or PyTorch) training entrypoint (`molbakery-train` or `python -m molbakery.train`)
that supports both CLI flags or YAML configs settings (`CLI > YAML > default` precedence). Example configs can be found
in the tutorial directory.

### Single-Node Pretraining & Fine-Tuning

```bash
# flags can be given in CLI or as a config.yaml file
molbakery-train --config config.yaml
python -m molbakery.train --backend torch --config config.yaml
python -m molbakery.train --backend mlx   --config config.yaml

# fine-tune the model
molbakery-train --config finetune-config.yaml
```

### In the Works: Multi-GPU / Distributed Training

```bash
# Multi-GPU Linux PyTorch DDP
torchrun --nproc_per_node=4 -m molbakery.train_torch --config config.yaml

# Multi-Mac MLX OpenMPI
mpirun --hostfile host/hosts.txt .venv/bin/python -u -m molbakery.train_model --config config.yaml
```

---

## License

Licensed under the **Apache License 2.0** — see [LICENSE](https://github.com/tlint101/MolBakery/blob/main/LICENSE) for
details.
