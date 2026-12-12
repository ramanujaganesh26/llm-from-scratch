import json

from pathlib import Path

from datasets import load_dataset
from tqdm import tqdm


DATASET_NAME = "roneneldan/TinyStories"

DATA_DIR = Path("data/tinystories")

TRAIN_STORIES = 50_000
VAL_STORIES = 2_000


def prepare_split(split, limit, filename):

    print(f"\nPreparing {split} dataset...")

    dataset = load_dataset(
        DATASET_NAME,
        split=split,
        streaming=True
    )

    output_path = DATA_DIR / filename

    temporary_path = output_path.with_suffix(".tmp")

    total_tokens = 0
    total_stories = 0

    with open(temporary_path, "wb") as file:

        for example in tqdm(
            dataset.take(limit),
            total=limit,
            desc=split
        ):

            text = example["text"].strip()

            if not text:
                continue

            # Separate individual stories
            text = text + "\n\n"

            # Convert text into UTF-8 bytes
            token_bytes = text.encode("utf-8")

            # Save directly to binary file
            file.write(token_bytes)

            total_tokens += len(token_bytes)

            total_stories += 1

    if total_stories == 0:
        raise ValueError("No stories were processed")

    temporary_path.replace(output_path)

    file_size = output_path.stat().st_size

    print("\nDataset preparation completed")

    print(f"Stories: {total_stories:,}")
    print(f"Tokens: {total_tokens:,}")
    print(f"File size: {file_size / 1024**2:.2f} MB")
    print(f"Saved to: {output_path}")

    return {
        "stories": total_stories,
        "tokens": total_tokens,
        "file_size_bytes": file_size
    }


def main():

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 60)
    print("GPT DATASET PREPARATION")
    print("=" * 60)

    train_stats = prepare_split(
        split="train",
        limit=TRAIN_STORIES,
        filename="train.bin"
    )

    val_stats = prepare_split(
        split="validation",
        limit=VAL_STORIES,
        filename="val.bin"
    )

    metadata = {
        "dataset": DATASET_NAME,
        "tokenizer": "utf-8-byte-level",
        "vocab_size": 256,
        "dtype": "uint8",
        "train": train_stats,
        "validation": val_stats
    }

    metadata_path = DATA_DIR / "metadata.json"

    with open(
        metadata_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    print("\n" + "=" * 60)
    print("ALL DATASETS PREPARED SUCCESSFULLY")
    print("=" * 60)

    print(f"Training tokens: {train_stats['tokens']:,}")

    print(f"Validation tokens: {val_stats['tokens']:,}")

    print(f"Metadata saved to: {metadata_path}")


if __name__ == "__main__":
    main()