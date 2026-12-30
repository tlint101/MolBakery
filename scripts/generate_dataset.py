from molbakery import ProcessDataset, total_time
import time

# filepath to output directory
# the csv filepath must contain molecules for training/fine-tuning the model
# after running the file, output_dir will contain files split in train/test/valid split in .txt and .bin format
output_dir = "path/to/output_dir"
input_csv = "path/to/csv"


if __name__ == "__main__":
    start_time = time.time()

    # process data
    data = ProcessDataset(output_dir=output_dir)
    data.prepare_dataset(input_csv=input_csv, batch_size=100_000, split=(0.95, 0.025, 0.025))
    data.generate_tokens(vocab_size=20_000) # use original base tokens if fine-tuning
    data.generate_bin(chunk_size=100_000)

    # output time
    print(f"Total Prep Time: {total_time(start_time)}")
