import torch
import torch.nn as nn

from src.model.config import GPTConfig
from src.model.embeddings import GPTEmbeddings
from src.model.attention import CausalSelfAttention
from src.model.feedforward import FeedForward
from src.model.layernorm import LayerNorm


class TransformerBlock(nn.Module):

    def __init__(self, config: GPTConfig):
        super().__init__()

        # First layer normalization
        self.ln1 = LayerNorm(config.embedding_dim)

        # Causal multi-head attention
        self.attention = CausalSelfAttention(config)

        # Second layer normalization
        self.ln2 = LayerNorm(config.embedding_dim)

        # Feed-forward neural network
        self.ffn = FeedForward(config)

    def forward(self, x):

        # Attention with residual connection
        x = x + self.attention(self.ln1(x))

        # Feed-forward with residual connection
        x = x + self.ffn(self.ln2(x))

        return x


if __name__ == "__main__":

    torch.manual_seed(42)

    config = GPTConfig()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    embeddings = GPTEmbeddings(config).to(device)

    transformer = TransformerBlock(config).to(device)

    embeddings.eval()
    transformer.eval()

    text = "ramanuja"

    token_ids = list(text.encode("utf-8"))

    input_tensor = torch.tensor(
        [token_ids],
        dtype=torch.long,
        device=device
    )

    print("=" * 55)
    print("TRANSFORMER BLOCK")
    print("=" * 55)

    print("Device:", device)
    print("Input Text:", text)
    print("Token IDs:", token_ids)

    with torch.no_grad():

        # Step 1: Input embeddings
        x = embeddings(input_tensor)

        # Step 2: First normalization
        norm1 = transformer.ln1(x)

        # Step 3: Attention
        attention_output = transformer.attention(norm1)

        # Step 4: First residual connection
        residual1 = x + attention_output

        # Step 5: Second normalization
        norm2 = transformer.ln2(residual1)

        # Step 6: Feed-forward network
        ffn_output = transformer.ffn(norm2)

        # Step 7: Second residual connection
        residual2 = residual1 + ffn_output

        # Complete Transformer block
        output = transformer(x)

    print("\n--- Tensor Shapes ---")

    print("Input Embeddings:", x.shape)
    print("LayerNorm 1:", norm1.shape)
    print("Attention Output:", attention_output.shape)
    print("Residual 1:", residual1.shape)
    print("LayerNorm 2:", norm2.shape)
    print("FFN Output:", ffn_output.shape)
    print("Residual 2:", residual2.shape)
    print("Final Output:", output.shape)

    print("\n--- Numerical Values ---")

    print("\nOriginal Embedding:")
    print(x[0, 0, :10])

    print("\nAfter Attention:")
    print(attention_output[0, 0, :10])

    print("\nAfter First Residual:")
    print(residual1[0, 0, :10])

    print("\nAfter Feed Forward:")
    print(ffn_output[0, 0, :10])

    print("\nFinal Transformer Output:")
    print(output[0, 0, :10])

    print("\n--- Parameter Breakdown ---")

    for name, module in transformer.named_children():

        parameters = sum(
            p.numel() for p in module.parameters()
        )

        print(f"{name}: {parameters:,}")

    total_parameters = sum(
        p.numel() for p in transformer.parameters()
    )

    print(
        f"\nTotal Transformer Parameters: "
        f"{total_parameters:,}"
    )

    # Test 1: Verify output shape
    assert output.shape == x.shape

    # Test 2: Verify numerical stability
    assert torch.isfinite(output).all()

    # Test 3: Verify residual calculation
    torch.testing.assert_close(output, residual2)

    # Test 4: Verify parameter count
    assert total_parameters == 787456

    # Test 5: Verify gradient flow
    transformer.train()

    train_input = x.detach().requires_grad_(True)

    train_output = transformer(train_input)

    loss = train_output.square().mean()

    loss.backward()

    assert train_input.grad is not None

    assert torch.isfinite(train_input.grad).all()

    for name, parameter in transformer.named_parameters():

        assert parameter.grad is not None, name

        assert torch.isfinite(parameter.grad).all(), name

    print("\nGradient Flow: PASSED")
    print("Residual Connection Tests: PASSED")
    print("Transformer Block Tests: PASSED")