"""Offline smoke test verifying installation and all five MolBakery generation methods."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import pandas as pd
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from molbakery import MolBakery
from molbakery.backends import get_backend_module

_CORPUS = (
    "c1ccccc1",
    "c1ccncc1",
    "CC(=O)Oc1ccccc1C(=O)O",
    "c12ccc(C(=O)N2)cc1.C2",
    "0123456789()=[]@#+-./\\cCnNoOsSpPFClBrI",
)


def _create_tiny_model(dest: Path, backend: str) -> tuple[Path, Path]:
    tok = Tokenizer(models.BPE(unk_token="<UNK>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(
        _CORPUS,
        trainers.BpeTrainer(
            vocab_size=96,
            min_frequency=1,
            special_tokens=["<UNK>", "<START>", "<END>"],
            show_progress=False,
        ),
    )
    tokens_path = dest / "tokens.json"
    tok.save(str(tokens_path))

    vocab_size = tok.get_vocab_size()
    model_path = dest / "tiny.safetensors"
    metadata = {
        "vocab_size": str(vocab_size),
        "num_layers": "1",
        "dim": "16",
        "num_heads": "2",
        "context_size": "64",
    }

    if backend == "torch":
        from safetensors.torch import save_file
        from molbakery.backends.torch import Transformer

        model = Transformer(vocab_size=vocab_size, num_layers=1, dims=16, num_heads=2, checkpoint=False)
        state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
        save_file(state, str(model_path), metadata=metadata)
    else:
        import mlx.core as mx
        from mlx.utils import tree_flatten
        from molbakery.train_model import Transformer

        with mx.stream(mx.cpu):
            model = Transformer(vocab_size=vocab_size, num_layers=1, dims=16, num_heads=2, checkpoint=False)
            mx.eval(model.parameters())
        mx.save_safetensors(str(model_path), dict(tree_flatten(model.parameters())), metadata=metadata)

    return model_path, tokens_path


class TestMolBakerySmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        requested = os.environ.get("MOLBAKERY_TEST_BACKEND", "auto")
        cls.backend = get_backend_module(requested).BACKEND_NAME
        cls._tmp = tempfile.TemporaryDirectory(prefix="molbakery_smoke_")
        model_path, tokens_path = _create_tiny_model(Path(cls._tmp.name), cls.backend)
        cls.bakery = MolBakery(model_path, tokens_path, filters="PAINS", backend=cls.backend)
        cls.bakery.load_model(device="cpu")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def _assert_df(self, df: pd.DataFrame) -> None:
        self.assertIsInstance(df, pd.DataFrame)
        self.assertIn("smiles", df.columns)

    def test_loaded_backend_and_device(self) -> None:
        self.assertEqual(self.bakery.backend, self.backend)
        self.assertEqual(self.bakery.device, "cpu")

    def test_bake(self) -> None:
        self._assert_df(self.bakery.bake(n_mols=1, max_attempts=2, batch_size=4, temp=0.7))

    def test_decorate(self) -> None:
        self._assert_df(
            self.bakery.decorate("c1ccc(C(=O)N*)cc1", n_mols=1, max_attempts=2, batch_size=4, temp=0.7)
        )

    def test_assemble(self) -> None:
        self._assert_df(
            self.bakery.assemble("c1ccccc1*", "c1ccncc1*", n_mols=1, max_attempts=2, batch_size=4, temp=0.7)
        )

    def test_char(self) -> None:
        self._assert_df(
            self.bakery.char(
                ["CC(=O)Oc1ccccc1C(=O)O"],
                n_decoys=1,
                pool_size=8,
                batch_size=4,
                temp=1.0,
                verbose=False,
                gpu=False,
            )
        )

    def test_proof(self) -> None:
        self._assert_df(
            self.bakery.proof(
                "CC(=O)Oc1ccccc1C(=O)O",
                n_per_cut=1,
                max_attempts=2,
                batch_size=4,
                temp=1.0,
                tanimoto_cutoff=0.0,
            )
        )


if __name__ == "__main__":
    unittest.main()
