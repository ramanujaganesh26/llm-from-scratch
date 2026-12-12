import torch
import torch.nn as nn

from src.model.config import GPTConfig
from src.model.embeddings import GPTEmbeddings
from src.model.attention import CausalSelfAttention


class FeedForward(nn.Module):

    def __init__(self, config: GPTConfig):
        super().__init__()

        # Expand embedding dimensions
        self.fc1 = nn.Linear(
            config.embedding_dim,
            4 * config.embedding_dim,
            bias=config.bias
        )

        # Non-linear activation
        self.activation = nn.GELU()

        # Project back to embedding dimensions
        self.fc2 = nn.Linear(
            4 * config.embedding_dim,
            config.embedding_dim,
            bias=config.bias
        )

        # Regularization
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):

        x = self.fc1(x)

        x = self.activation(x)

        x = self.fc2(x)

        x = self.dropout(x)

        return x


if __name__ == "__main__":

    torch.manual_seed(42)

    config = GPTConfig()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    embeddings = GPTEmbeddings(config).to(device)
    attention = CausalSelfAttention(config).to(device)
    feedforward = FeedForward(config).to(device)

    embeddings.eval()
    attention.eval()
    feedforward.eval()

    text = "ramanuja"

    token_ids = list(text.encode("utf-8"))

    input_tensor = torch.tensor(
        [token_ids],
        dtype=torch.long,
        device=device
    )

    with torch.no_grad():

        # Step 1: Generate embeddings
        x = embeddings(input_tensor)

        # Step 2: Apply attention
        attention_output = attention(x)

        # Step 3: Expand dimensions
        expanded = feedforward.fc1(attention_output)

        # Step 4: Apply GELU
        activated = feedforward.activation(expanded)

        # Step 5: Apply complete FFN
        output = feedforward(attention_output)

    print("=" * 50)
    print("FEED-FORWARD NEURAL NETWORK")
    print("=" * 50)

    print("Device:", device)
    print("Input Text:", text)

    print("\nEmbedding Shape:", x.shape)
    print("Attention Shape:", attention_output.shape)
    print("Expanded Shape:", expanded.shape)
    print("Activated Shape:", activated.shape)
    print("Final Output Shape:", output.shape)

    print("\nBefore GELU:")
    print(expanded[0, 0, :10])

    print("\nAfter GELU:")
    print(activated[0, 0, :10])

    print("\nFinal Output:")
    print(output[0, 0, :10])

    total_parameters = sum(
        p.numel() for p in feedforward.parameters()
    )

    print("\nTotal FFN Parameters:", total_parameters)

    # Validation tests
    assert output.shape == attention_output.shape

    assert expanded.shape[-1] == 4 * config.embedding_dim

    assert torch.isfinite(output).all()

    print("\nFeed-Forward Tests: PASSED")