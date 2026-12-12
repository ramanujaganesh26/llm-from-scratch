import torch
import torch.nn as nn

from src.model.config import GPTConfig


class LayerNorm(nn.Module):

    def __init__(self, embedding_dim: int, eps: float = 1e-5):
        super().__init__()

        self.eps = eps

        # Learnable scaling parameter
        self.gamma = nn.Parameter(
            torch.ones(embedding_dim)
        )

        # Learnable shifting parameter
        self.beta = nn.Parameter(
            torch.zeros(embedding_dim)
        )

    def forward(self, x):

        # Step 1: Calculate mean
        mean = x.mean(
            dim=-1,
            keepdim=True
        )

        # Step 2: Calculate variance
        variance = x.var(
            dim=-1,
            keepdim=True,
            unbiased=False
        )

        # Step 3: Normalize
        normalized = (
            (x - mean)
            / torch.sqrt(variance + self.eps)
        )

        # Step 4: Apply scale and shift
        output = self.gamma * normalized + self.beta

        return output


if __name__ == "__main__":

    torch.manual_seed(42)

    config = GPTConfig()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 50)
    print("LAYER NORMALIZATION")
    print("=" * 50)

    print("Device:", device)

    # Simple mathematical example
    sample = torch.tensor(
        [[2.0, 4.0, 6.0, 8.0]],
        device=device
    )

    sample_norm = LayerNorm(4).to(device)

    with torch.no_grad():
        result = sample_norm(sample)

    print("\n--- Simple Example ---")

    print("Input:", sample)

    print("Mean:", sample.mean().item())

    print(
        "Variance:",
        sample.var(unbiased=False).item()
    )

    print("Normalized Output:", result)

    # Test with actual GPT dimensions
    layer_norm = LayerNorm(
        config.embedding_dim
    ).to(device)

    x = torch.randn(
        1, 8, config.embedding_dim,
        device=device
    )

    output = layer_norm(x)

    print("\n--- GPT Layer Normalization ---")

    print("Input Shape:", x.shape)
    print("Output Shape:", output.shape)

    print("\nBefore Normalization:")
    print(x[0, 0, :10])

    print("\nAfter Normalization:")
    print(output[0, 0, :10])

    print("\nMean After Normalization:")
    print(output.mean(dim=-1))

    print("\nVariance After Normalization:")
    print(output.var(dim=-1, unbiased=False))

    total_parameters = sum(
        p.numel() for p in layer_norm.parameters()
    )

    print("\nTrainable Parameters:", total_parameters)

    # Compare against PyTorch implementation
    reference = nn.LayerNorm(
        config.embedding_dim,
        eps=1e-5
    ).to(device)

    reference_output = reference(x)

    torch.testing.assert_close(
        output,
        reference_output,
        atol=1e-5,
        rtol=1e-5
    )

    # Verify output dimensions
    assert output.shape == x.shape

    # Verify numerical stability
    assert torch.isfinite(output).all()

    # Verify gradient calculation
    output.square().mean().backward()

    assert layer_norm.gamma.grad is not None
    assert layer_norm.beta.grad is not None

    print("\nLayer Normalization Tests: PASSED")