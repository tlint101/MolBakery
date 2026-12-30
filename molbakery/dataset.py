import time
import numpy as np
import pandas as pd
import datamol as dm
import safe
import random
import itertools
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor
from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders
from pathlib import Path
from typing import Optional
from molbakery.train_common import total_time


class ProcessDataset:
    """
    Module to prepare datasets for training
    """

    def __init__(self, output_dir: Optional = None):
        # set base Path
        self.base_path = Path(output_dir) if output_dir else Path("model_dataset")
        self.base_path.mkdir(exist_ok=True, parents=True)

        # filepaths
        self.train_path = self.base_path / "train.txt"
        self.valid_path = self.base_path / "valid.txt"
        self.test_path = self.base_path / "test.txt"

        # files to write
        self.files = {}
        self.counts = {"train": 0, "valid": 0, "test": 0}
        self.files_exist = False

        # check each if file exists
        train_exists = self.train_path.exists()
        valid_exists = self.valid_path.exists()
        test_exists = self.test_path.exists()

        # set flat
        self.files_exist = train_exists and valid_exists and test_exists

        # check if tokens.json exists. Fine-tuning should use the original tokens.json file
        self.tokens_path = self.base_path / "tokens.json"

        # file check
        print(f"Train file exists: {train_exists}")
        print(f"Valid file exists: {valid_exists}")
        print(f"Test file exists: {test_exists}")
        print(f"All .txt files exist: {self.files_exist}")
        print(f"Tokens file exists: {self.tokens_path.exists()}")

        self.bin_path = None
        self.tokenizer = None

    def close_files(self):
        for f in self.files.values():
            if f and not f.closed:  # only close file if open
                f.close()

    def prepare_dataset(self, input_csv, batch_size=100_000, split=(0.95, 0.025, 0.025)):
        """
        Reads CSV file in chunks, converts in parallel, and writes to splits.
        :param input_csv: str
            Filepath of csv file.
        :param batch_size: int
            Set the batch size of csv processing.
        :param split: tuple
            Set the split ratio. Ratio will be set for (train, valid, test).
        """
        if abs(sum(split) - 1.0) > 1e-9:
            raise ValueError(f"split must sum to 1, got {split} (sum {sum(split)})")

        if self.files_exist:
            return print("Train/Test/Valid Files Exist. Skipping Dataset Processing...")
        else:
            print("Train/Test/Valid Files do not exist! Create new files...")

        # count time
        start = time.time()
        total_processed = 0
        self.counts = {"train": 0, "valid": 0, "test": 0}

        # set to generate files when preparation completes
        split_paths = {"train": self.train_path, "valid": self.valid_path, "test": self.test_path}
        partials = {k: v.with_suffix(".partial") for k, v in split_paths.items()}
        chunk_iterator = None
        completed = False

        try:
            # read csv in chunks
            chunk_iterator = pd.read_csv(input_csv, chunksize=batch_size)
            self.files = {}
            for k, v in partials.items():
                self.files[k] = open(v, "w", encoding="utf-8")

            # convert files in parallel
            with ProcessPoolExecutor() as executor:
                print("Preparing .txt files...")
                for chunk in tqdm(chunk_iterator, desc="Processing Batches"):
                    smiles_list = chunk['smiles'].tolist()

                    # convert smiles to safe
                    safe_results = list(executor.map(_to_safe, smiles_list))

                    # split into train/valid/test set
                    for safe_str in safe_results:
                        if safe_str:
                            self._write_to_split(safe_str, split)

                    total_processed += len(smiles_list)

                    # print time for each chunk
                    print(f"Batch processed: {total_processed} molecules | Elapsed time: {total_time(start)}")

            self.close_files()

            # if nothing is converted, do not generate .txt
            written = sum(self.counts.values())
            if written == 0:
                raise ValueError(
                    f"No molecules converted from {input_csv} ({total_processed:,} rows read). "
                    f"Check the CSV has a 'smiles' column containing valid SMILES.")

            for name, partial in partials.items():
                partial.replace(split_paths[name])
            self.files_exist = True
            completed = True
        finally:
            self.close_files()
            self.files = {}
            if chunk_iterator is not None:
                chunk_iterator.close()
            if not completed:
                for partial in partials.values():
                    partial.unlink(missing_ok=True)

        print(f"Processed {total_processed} molecules total.")
        print(f"Failed conversion: {total_processed - written:,}")
        print(f"Train size: {self.counts['train']:,}")
        print(f"Valid size: {self.counts['valid']:,}")
        print(f"Test size:  {self.counts['test']:,}")

    def _write_to_split(self, safe_str, split=(0.95, 0.025, 0.025)):
        """
        Split the data into train/valid/test set.
        :param safe_str:
            SAFE string.
        :param split:
            Set the split ratio. Ratio will be set for (train, valid, test).
        :return:
        """
        r = random.random()
        split_name = "train" if r < split[0] else ("valid" if r < split[0] + split[1] else "test")
        self.files[split_name].write(safe_str + "\n")
        self.counts[split_name] += 1

    def generate_tokens(self, vocab_size: int = 20000, output_dir: Optional[str] = None, stream: bool = False,
                        stream_sample: int = 5_000_000, ):
        """
        Convert SAFE strings into tokens
        :param vocab_size: int
            Set the vocabulary size of the model.
        :param output_dir: Optional[str]
            Set the directory location to save the dataset.
        :param stream: bool
            Whether to slice the data and use a subset for tokenizing.
        :param stream_sample: int
            The number of samples to take if streaming the dataset.
        """
        if output_dir is None:
            output_dir = self.base_path
        else:
            output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        files_to_tokenize = [
            str(self.train_path),
            str(self.valid_path),
            str(self.test_path)
        ]

        # initialize a BPE tokenizer
        tokenizer = Tokenizer(models.BPE(unk_token="<UNK>"))
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()

        # add special tokens
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            special_tokens=["<UNK>", "<START>", "<END>"],  # Unknown, Start, Stop
            show_progress=True
        )

        # tokenize dataset
        if stream:
            print(f"Streaming {stream_sample} for Tokens...")
            full_stream = _batch_strip(files_to_tokenize)
            subset_stream = itertools.islice(full_stream, stream_sample)
            tokenizer.train_from_iterator(subset_stream, trainer)
        else:
            tokenizer.train_from_iterator(_batch_strip(files_to_tokenize), trainer)

        # save tokenizer.json
        self.tokens_path = output_dir / "tokens.json"
        tokenizer.save(str(self.tokens_path))  # convert Path object to str
        print(f"Dataset Tokenized! Saved to {self.tokens_path}")

    def generate_bin(self, chunk_size=100_000):
        """
        Convert the .txt files into .bin files to reduce memory.
        :return:
        """
        text_paths = [self.train_path, self.valid_path, self.test_path]
        for path in text_paths:
            # print(path)  # for debugging
            if not path.exists():
                raise FileNotFoundError(f"Missing file: {path}")

        # load Tokenizer. When fine-tuning, teh base model's tokens.json file must be in the dir
        if not Path(self.tokens_path).exists():
            raise FileNotFoundError(
                f"No tokens.json in {self.base_path}. For fine-tuning, copy the base model's "
                f"tokens.json here (a new vocab makes pretrained weights meaningless); "
                f"for a new dataset, run generate_tokens() first.")
        self.tokenizer = Tokenizer.from_file(str(self.tokens_path))
        vocab_size = self.tokenizer.get_vocab_size()
        if vocab_size > 65535:
            raise ValueError(
                f"Tokenizer vocab_size ({vocab_size}) exceeds uint16 limit (65535); "
                f"cannot encode into uint16 .bin files without overflow."
            )

        # create bin
        for path in text_paths:
            self.bin_path = path.with_suffix(".bin")

            if not self.bin_path.exists():
                print(f"Processing {path} to {self.bin_path.name}...")
                self._create_binary_dataset(path, chunk_size=chunk_size)

    def _create_binary_dataset(self, filepath, chunk_size=100_000):
        """
        Reads text file in chunks, tokenizes, and writes uint16 bytes atomically via a .partial file.
        """
        # validate <START> and <END> special tokens explicitly
        sos_id = self.tokenizer.token_to_id("<START>")
        eos_id = self.tokenizer.token_to_id("<END>")
        if sos_id is None:
            raise ValueError(f"{self.tokens_path} has no <START> token; cannot frame .bin sequences.")
        if eos_id is None:
            raise ValueError(f"{self.tokens_path} has no <END> token; cannot frame .bin sequences.")

        partial_path = self.bin_path.with_suffix(self.bin_path.suffix + ".partial")
        try:
            # open binary file atomically via .partial
            with open(filepath, "r", encoding="utf-8") as f_in, \
                    open(partial_path, "wb") as f_out:

                lines_buffer = []

                for line in tqdm(f_in, desc="Tokenizing & Writing Binary"):
                    line = line.strip()
                    if not line:
                        continue

                    lines_buffer.append(line)

                    # when buffer is full, process and flush to disk
                    if len(lines_buffer) >= chunk_size:
                        self._write_chunk(lines_buffer, f_out, sos_id, eos_id)
                        lines_buffer = []

                # process remaining lines
                if lines_buffer:
                    self._write_chunk(lines_buffer, f_out, sos_id, eos_id)

            partial_path.replace(self.bin_path)
        except BaseException:
            partial_path.unlink(missing_ok=True)
            raise

    def _write_chunk(self, lines, f_out, sos_id, eos_id):
        """
        Helper to tokenize a list of strings and write binary to file
        """
        batch_encoded = self.tokenizer.encode_batch(lines)
        all_ids = []
        for enc in batch_encoded:
            # add START token
            all_ids.append(sos_id)
            # add molecule tokens
            all_ids.extend(enc.ids)
            # add END token
            all_ids.append(eos_id)

        # Convert to uint16 and write raw bytes
        arr = np.array(all_ids, dtype=np.uint16)
        f_out.write(arr.tobytes())


class Load:
    """
    Support functions to load the custom dataset into class Transformer() using Memory Mapping
    """

    def __init__(self, directory_path, max_tokens=None, verbose=True):
        """
        Directory path to map tokenized dataset split. Tokens will be read from disk only when loaded.
        :param directory_path:
            Path to directory containing the .bin file for train/test/valid and token ids. Files are written by
            ProcessDataset.
        :param max_tokens:
            Optional. Keep only the first max_tokens tokens. None (default) or 0 keeps the whole file.
        :param verbose:
            Print the number of tokens loaded.
        """
        self.bin_path = Path(directory_path)
        if not self.bin_path.exists():
            raise FileNotFoundError(f"Missing file: {self.bin_path}")
        file_bytes = self.bin_path.stat().st_size
        if file_bytes == 0:
            raise ValueError(f"Empty .bin file (0 bytes): {self.bin_path}")
        if file_bytes % 2 != 0:
            raise ValueError(
                f"Corrupt .bin file ({file_bytes} bytes is not a multiple of 2 for uint16): {self.bin_path}"
            )

        if max_tokens is not None and max_tokens < 0:
            raise ValueError(f"max_tokens must be >= 0 or None, got {max_tokens}")

        # to load full .bin data
        self.data = np.memmap(self.bin_path, dtype=np.uint16, mode='r')

        if max_tokens:
            self.data = self.data[:max_tokens]

        self.size = self.data.size
        if verbose:
            print(f"Successfully loaded {self.size:,} tokens into memory.")

    def __getitem__(self, idx):
        return self.data[idx]

    def __len__(self):
        return len(self.data)


def stream(token_path, iterate_batches, batch_size, context_size, train):
    if iterate_batches is None:
        from molbakery.train_common import iterate_batches_np as iterate_batches
    tokenizer = Tokenizer.from_file(str(token_path))
    start_id = tokenizer.token_to_id("<START>")
    if start_id is None:
        raise ValueError(f"{token_path} has no <START> token; cannot align batches.")

    batch_sizes = (
        [int(batch_size)]
        if isinstance(batch_size, (int, np.integer)) and not isinstance(batch_size, bool)
        else list(batch_size)
    )
    print(f"Loaded {tokenizer.get_vocab_size()} tokens from vocabulary.")

    # --- 2. THE DIAGNOSTIC LOOP ---
    for batch in iterate_batches(batch_sizes, context_size, train, start_id):
        # Get the first sequence in this specific batch
        sample_indices = batch[0].tolist()

        # Decode token IDs using the ByteLevel BPE tokenizer (keeping special tokens visible for audit)
        sample_text = tokenizer.decode(sample_indices, skip_special_tokens=False)

        print(f"\n" + "=" * 50)
        print(f"--- DATA AUDIT: Batch Sample ---")
        print(f"First 3 Token IDs: {sample_indices[:3]}")
        print(f"Last 3 Token IDs:  {sample_indices[-3:]}")
        print(f"\nDECODED TEXT:\n{sample_text}")
        print("=" * 50 + "\n")

        # IMPORTANT: We break here just to inspect the first batch.
        # Remove 'break' when you want to actually start training.
        break


def _to_safe(smi):
    """
    Convert a SMILES string into a canonical SAFE string, or return None if invalid/uncuttable.
    """
    if not isinstance(smi, str) or not smi.strip():
        return None
    try:
        mol = dm.to_mol(smi)
        if mol is None:
            return None
        return safe.encode(mol, canonical=True)
    except Exception:
        return None


def _batch_strip(files):
    """strip possible whitespace"""
    for file_path in files:
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield line
