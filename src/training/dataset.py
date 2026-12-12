from pathlib import Path

import numpy as np
import torch


class TextDataset:

    def __init__(
        self,
        data_dir="data/tinystories",
        context_length=128,
        batch_size=32,
        device="cpu"
    ):

        self.data_dir = Path(data_dir)

        self.context_length = context_length
        self.batch_size = batch_size
        self.device = device

        self.train_data = np.memmap(
            self.data_dir / "train.bin",
            dtype=np.uint8,
            mode="r"
        )

        self.val_data = np.memmap(
            self.data_dir / "val.bin",
            dtype=np.uint8,
            mode="r"
        )

        if min(len(self.train_data), len(self.val_data)) <= context_length:
            raise ValueError("Dataset is too small")

    def get_batch(self, split="train"):

        if split == "train":
            data = self.train_data

        elif split == "val":
            data = self.val_data

        else:
            raise ValueError("Invalid dataset split")

        # Select random starting positions
        indices = torch.randint(
            0,
            len(data) - self.context_length,
            (self.batch_size,)
        )

        # Create input sequences
        x = torch.stack([
            torch.from_numpy(
                data[i:i + self.context_length]
                .astype(np.int64)
            )
            for i in indices.tolist()
        ])

        # Create next-token targets
        y = torch.stack([
            torch.from_numpy(
                data[i + 1:i + self.context_length + 1]
                .astype(np.int64)
            )
            for i in indices.tolist()
        ])

        return (
            x.to(self.device),
            y.to(self.device)
        )


if __name__ == "__main__":

    from src.model.config import GPTConfig
    from src.model.gpt import GPT

    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    config = GPTConfig()

    dataset = TextDataset(
        context_length=config.context_length,
        batch_size=32,
        device=device
    )

    print("=" * 60)
    print("GPT DATASET VERIFICATION")
    print("=" * 60)

    print("Device:", device)

    print(
        f"Training Tokens: {len(dataset.train_data):,}"
    )

    print(
        f"Validation Tokens: {len(dataset.val_data):,}"
    )

    x, y = dataset.get_batch("train")

    print("\nInput Shape:", x.shape)
    print("Target Shape:", y.shape)

    print("\nFirst 20 Input IDs:")
    print(x[0, :20].tolist())

    print("\nFirst 20 Target IDs:")
    print(y[0, :20].tolist())

    print("\nDecoded Input:")

    print(
        bytes(x[0].tolist()).decode(
            "utf-8",
            errors="replace"
        )
    )

    print("\nDecoded Target:")

    print(
        bytes(y[0].tolist()).decode(
            "utf-8",
            errors="replace"
        )
    )

    # Verify next-token alignment
    assert torch.equal(
        x[:, 1:],
        y[:, :-1]
    )

    assert x.shape == (32, config.context_length)
    assert y.shape == x.shape

    assert x.min() >= 0
    assert x.max() < config.vocab_size

    print("\nDataset Tests: PASSED")

    # Verify dataset and GPT integration
    model = GPT(config).to(device)

    model.eval()

    with torch.no_grad():

        logits, loss = model(x, y)

    print("\n--- Model Integration Test ---")

    print("Logits Shape:", logits.shape)

    print("Initial Loss:", round(loss.item(), 4))

    print(
        f"Model Parameters: {model.count_parameters():,}"
    )

    assert logits.shape == (
        32,
        config.context_length,
        config.vocab_size
    )

    assert torch.isfinite(loss)

    print("\nGPT Integration Test: PASSED")