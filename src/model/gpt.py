import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.config import GPTConfig
from src.model.embeddings import GPTEmbeddings
from src.model.transformer import TransformerBlock
from src.model.layernorm import LayerNorm


class GPT(nn.Module):

    def __init__(self, config: GPTConfig):
        super().__init__()

        self.config = config

        # Token and positional embeddings
        self.embeddings = GPTEmbeddings(config)

        # Stack independent Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(config)
            for _ in range(config.num_layers)
        ])

        # Final layer normalization
        self.final_norm = LayerNorm(
            config.embedding_dim
        )

        # Language model output head
        self.lm_head = nn.Linear(
            config.embedding_dim,
            config.vocab_size,
            bias=False
        )

        # Initialize model weights
        self.apply(self._init_weights)

        # Scale residual projection weights
        for block in self.blocks:

            std = 0.02 / math.sqrt(2 * config.num_layers)

            nn.init.normal_(
                block.attention.out_proj.weight,
                mean=0.0,
                std=std
            )

            nn.init.normal_(
                block.ffn.fc2.weight,
                mean=0.0,
                std=std
            )

    @staticmethod
    def _init_weights(module):

        if isinstance(module, nn.Linear):

            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )

            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):

            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )

    def forward(self, input_ids, targets=None):

        batch_size, seq_length = input_ids.shape

        if seq_length > self.config.context_length:
            raise ValueError(
                f"Sequence length {seq_length} exceeds "
                f"context length {self.config.context_length}"
            )

        # Step 1: Generate embeddings
        x = self.embeddings(input_ids)

        # Step 2: Process Transformer blocks
        for block in self.blocks:
            x = block(x)

        # Step 3: Final normalization
        x = self.final_norm(x)

        # Step 4: Generate vocabulary logits
        logits = self.lm_head(x)

        # Step 5: Calculate training loss
        loss = None

        if targets is not None:

            if targets.shape != input_ids.shape:
                raise ValueError(
                    "Targets must match input shape"
                )

            loss = F.cross_entropy(
                logits.reshape(-1, self.config.vocab_size),
                targets.reshape(-1)
            )

        return logits, loss

    def count_parameters(self):

        return sum(
            p.numel()
            for p in self.parameters()
            if p.requires_grad
        )

    @torch.no_grad()
    def generate(
        self,
        input_ids,
        max_new_tokens=50,
        temperature=1.0,
        top_k=None
    ):

        if temperature <= 0:
            raise ValueError(
                "Temperature must be greater than zero"
            )

        if top_k is not None and top_k < 1:
            raise ValueError("top_k must be positive")

        if input_ids.size(1) == 0:
            raise ValueError("Input cannot be empty")

        was_training = self.training
        self.eval()

        try:

            for _ in range(max_new_tokens):

                # Keep only the available context
                context = input_ids[
                    :, -self.config.context_length:
                ]

                logits, _ = self(context)

                # Select the final position
                logits = logits[:, -1, :]

                # Apply temperature
                logits = logits / temperature

                # Optional top-k filtering
                if top_k is not None:

                    values, _ = torch.topk(
                        logits,
                        min(top_k, logits.size(-1))
                    )

                    logits = logits.masked_fill(
                        logits < values[:, [-1]],
                        float("-inf")
                    )

                # Convert logits to probabilities
                probabilities = F.softmax(
                    logits,
                    dim=-1
                )

                # Sample next token
                next_token = torch.multinomial(
                    probabilities,
                    num_samples=1
                )

                # Append predicted token
                input_ids = torch.cat(
                    [input_ids, next_token],
                    dim=1
                )

            return input_ids

        finally:
            self.train(was_training)


if __name__ == "__main__":

    torch.manual_seed(42)

    config = GPTConfig()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = GPT(config).to(device)

    print("=" * 60)
    print("GPT LANGUAGE MODEL")
    print("=" * 60)

    print("Device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    print("\n--- Model Configuration ---")

    print("Vocabulary Size:", config.vocab_size)
    print("Context Length:", config.context_length)
    print("Embedding Dimensions:", config.embedding_dim)
    print("Attention Heads:", config.num_heads)
    print("Transformer Blocks:", config.num_layers)

    print("\n--- Parameter Breakdown ---")

    for name, module in model.named_children():

        parameters = sum(
            p.numel() for p in module.parameters()
        )

        print(f"{name}: {parameters:,}")

    print(
        f"\nTotal Trainable Parameters: "
        f"{model.count_parameters():,}"
    )

    # Example training sequence
    text = "ramanuja"

    token_ids = list(text.encode("utf-8"))

    tokens = torch.tensor(
        [token_ids],
        dtype=torch.long,
        device=device
    )

    # Prepare shifted training inputs
    inputs = tokens[:, :-1]
    targets = tokens[:, 1:]

    print("\n--- Training Example ---")

    print("Original Text:", text)
    print("Input IDs:", inputs.tolist())
    print("Target IDs:", targets.tolist())

    # Forward pass
    model.train()

    logits, loss = model(inputs, targets)

    print("\n--- Forward Pass ---")

    print("Input Shape:", inputs.shape)
    print("Logits Shape:", logits.shape)
    print("Initial Loss:", round(loss.item(), 4))

    # Backpropagation
    model.zero_grad(set_to_none=True)

    loss.backward()

    for name, parameter in model.named_parameters():

        assert parameter.grad is not None, name

        assert torch.isfinite(parameter.grad).all(), name

    print("Backpropagation: PASSED")

    # Next-token prediction
    model.eval()

    with torch.no_grad():

        prediction_logits, _ = model(tokens)

        last_logits = prediction_logits[:, -1, :]

        probabilities = F.softmax(
            last_logits,
            dim=-1
        )

        top_probs, top_ids = torch.topk(
            probabilities,
            k=5
        )

    print("\n--- Top 5 Next Token Predictions ---")

    for token_id, probability in zip(
        top_ids[0].tolist(),
        top_probs[0].tolist()
    ):

        token = bytes([token_id])

        print(
            f"Token ID: {token_id:3d} | "
            f"Byte: {token!r} | "
            f"Probability: {probability * 100:.4f}%"
        )

    # Generate sample text
    generated = model.generate(
        tokens,
        max_new_tokens=30,
        temperature=0.8,
        top_k=20
    )

    generated_text = bytes(
        generated[0].tolist()
    ).decode("utf-8", errors="replace")

    print("\n--- Untrained Model Generation ---")

    print("Input:", text)
    print("Generated:", repr(generated_text))

    # Validation tests
    assert model.count_parameters() == 3314176

    assert logits.shape == (
        1, 7, config.vocab_size
    )

    assert torch.isfinite(loss)

    assert generated.shape == (1, 38)

    assert torch.allclose(
        probabilities.sum(dim=-1),
        torch.ones(1, device=device),
        atol=1e-5
    )

    if device.type == "cuda":

        memory = torch.cuda.max_memory_allocated()

        print(
            f"\nPeak GPU Memory: "
            f"{memory / 1024**2:.2f} MB"
        )

    print("\nGPT Model Tests: PASSED")