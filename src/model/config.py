from dataclasses import dataclass


@dataclass
class GPTConfig:

    vocab_size: int = 256
    context_length: int = 128
    embedding_dim: int = 256
    num_heads: int = 4
    num_layers: int = 4
    dropout: float = 0.1
    bias: bool = False