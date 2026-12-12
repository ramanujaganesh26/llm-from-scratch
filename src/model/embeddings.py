import torch
import torch.nn as nn

from src.model.config import GPTConfig


class GPTEmbeddings(nn.Module):

    def __init__(self, config: GPTConfig):
        super().__init__()

        self.token_embedding = nn.Embedding(
            config.vocab_size,
            config.embedding_dim
        )

        self.position_embedding = nn.Embedding(
            config.context_length,
            config.embedding_dim
        )

        self.dropout = nn.Dropout(config.dropout)

    def forward(self, token_ids):

        batch_size, sequence_length = token_ids.shape

        if sequence_length > self.position_embedding.num_embeddings:
            raise ValueError("Input exceeds context length")

        positions = torch.arange(
            sequence_length,
            device=token_ids.device
        )

        token_vectors = self.token_embedding(token_ids)

        position_vectors = self.position_embedding(positions)

        embeddings = token_vectors + position_vectors

        return self.dropout(embeddings)


if __name__ == "__main__":

    torch.manual_seed(42)

    config = GPTConfig()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = GPTEmbeddings(config).to(device)

    model.eval()

    text = "ramanuja"

    token_ids = list(text.encode("utf-8"))

    input_tensor = torch.tensor(
        [token_ids],
        dtype=torch.long,
        device=device
    )

    with torch.no_grad():
        output = model(input_tensor)

    print("=" * 50)
    print("GPT EMBEDDING LAYER")
    print("=" * 50)

    print("Device:", device)
    print("Input Text:", text)
    print("Token IDs:", token_ids)
    print("Input Shape:", input_tensor.shape)
    print("Output Shape:", output.shape)

    print("\nFirst Token Embedding:")
    print(output[0, 0, :10])

    total_parameters = sum(
        p.numel() for p in model.parameters()
    )

    print("\nTotal Parameters:", total_parameters)