import math

import torch
import torch.nn as nn

from src.model.config import GPTConfig
from src.model.embeddings import GPTEmbeddings


class CausalSelfAttention(nn.Module):

    def __init__(self, config: GPTConfig):
        super().__init__()

        assert config.embedding_dim % config.num_heads == 0

        self.embedding_dim = config.embedding_dim
        self.num_heads = config.num_heads
        self.head_dim = config.embedding_dim // config.num_heads

        # Query projection
        self.query = nn.Linear(
            config.embedding_dim,
            config.embedding_dim,
            bias=config.bias
        )

        # Key projection
        self.key = nn.Linear(
            config.embedding_dim,
            config.embedding_dim,
            bias=config.bias
        )

        # Value projection
        self.value = nn.Linear(
            config.embedding_dim,
            config.embedding_dim,
            bias=config.bias
        )

        # Output projection
        self.out_proj = nn.Linear(
            config.embedding_dim,
            config.embedding_dim,
            bias=config.bias
        )

        self.attention_dropout = nn.Dropout(config.dropout)
        self.output_dropout = nn.Dropout(config.dropout)

        # Create causal mask
        self.register_buffer(
            "causal_mask",
            torch.tril(
                torch.ones(
                    config.context_length,
                    config.context_length,
                    dtype=torch.bool
                )
            )
        )

    def forward(self, x, return_attention=False):

        batch_size, seq_length, embedding_dim = x.shape

        if seq_length > self.causal_mask.size(0):
            raise ValueError("Input exceeds context length")

        # Step 1: Calculate Query, Key and Value
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        # Step 2: Split into multiple heads
        q = q.view(
            batch_size, seq_length,
            self.num_heads, self.head_dim
        ).transpose(1, 2)

        k = k.view(
            batch_size, seq_length,
            self.num_heads, self.head_dim
        ).transpose(1, 2)

        v = v.view(
            batch_size, seq_length,
            self.num_heads, self.head_dim
        ).transpose(1, 2)

        # Step 3: Calculate attention scores
        scores = q @ k.transpose(-2, -1)

        # Step 4: Scale attention scores
        scores = scores / math.sqrt(self.head_dim)

        # Step 5: Prevent access to future tokens
        mask = self.causal_mask[:seq_length, :seq_length]

        scores = scores.masked_fill(
            ~mask,
            float("-inf")
        )

        # Step 6: Convert scores into probabilities
        attention_weights = torch.softmax(
            scores,
            dim=-1
        )

        # Step 7: Apply attention dropout
        weights = self.attention_dropout(attention_weights)

        # Step 8: Calculate weighted values
        context = weights @ v

        # Step 9: Combine all attention heads
        context = context.transpose(1, 2).contiguous()

        context = context.view(
            batch_size,
            seq_length,
            embedding_dim
        )

        # Step 10: Output projection
        output = self.out_proj(context)

        output = self.output_dropout(output)

        if return_attention:
            return output, attention_weights

        return output


if __name__ == "__main__":

    torch.manual_seed(42)

    config = GPTConfig()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    embeddings = GPTEmbeddings(config).to(device)

    attention = CausalSelfAttention(config).to(device)

    embeddings.eval()
    attention.eval()

    text = "ramanuja"

    token_ids = list(text.encode("utf-8"))

    input_tensor = torch.tensor(
        [token_ids],
        dtype=torch.long,
        device=device
    )

    with torch.no_grad():

        x = embeddings(input_tensor)

        output, weights = attention(
            x,
            return_attention=True
        )

    print("=" * 50)
    print("CAUSAL MULTI-HEAD SELF-ATTENTION")
    print("=" * 50)

    print("Device:", device)
    print("Input Text:", text)
    print("Token IDs:", token_ids)

    print("\nEmbedding Shape:", x.shape)

    print("Number of Heads:", config.num_heads)

    print("Head Dimension:", attention.head_dim)

    print("Attention Weights Shape:", weights.shape)

    print("Output Shape:", output.shape)

    print("\nAttention Matrix - Head 1:")

    print(weights[0, 0].cpu().round(decimals=3))

    print("\nFirst Token Output:")

    print(output[0, 0, :10])

    total_parameters = sum(
        p.numel() for p in attention.parameters()
    )

    print("\nTotal Attention Parameters:", total_parameters)

    # Verify causal masking
    assert torch.all(torch.triu(weights, diagonal=1) == 0)

    # Verify probability distribution
    assert torch.allclose(
        weights.sum(dim=-1),
        torch.ones_like(weights.sum(dim=-1)),
        atol=1e-5
    )

    print("\nAttention Tests: PASSED")