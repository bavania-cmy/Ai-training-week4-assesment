import os
import numpy as np
import matplotlib.pyplot as plt

def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax."""
    x_shifted = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x_shifted)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)

def scaled_dot_product_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray, mask: np.ndarray = None):
    """
    Computes Attention(Q, K, V) = softmax((Q @ K^T) / sqrt(d_k)) @ V
    """
    d_k = Q.shape[-1]
    scores = np.matmul(Q, K.swapaxes(-1, -2)) / np.sqrt(d_k)

    if mask is not None:
        scores = np.where(mask == 0, -1e9, scores)

    attention_weights = softmax(scores, axis=-1)
    output = np.matmul(attention_weights, V)
    return output, attention_weights

def get_sinusoidal_positional_encoding(seq_len: int, d_model: int) -> np.ndarray:
    """
    Computes sinusoidal positional encoding matrix of shape (seq_len, d_model).
    PE(pos, 2i)   = sin(pos / 10000^(2i / d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))
    """
    positions = np.arange(seq_len)[:, np.newaxis]
    div_term = np.exp(np.arange(0, d_model, 2) * (-np.log(10000.0) / d_model))

    pe = np.zeros((seq_len, d_model))
    pe[:, 0::2] = np.sin(positions * div_term)
    pe[:, 1::2] = np.cos(positions * div_term)
    return pe

def plot_positional_encoding(pe: np.ndarray, save_path: str):
    plt.figure(figsize=(10, 5))
    cax = plt.imshow(pe, aspect="auto", cmap="RdBu", interpolation="nearest")
    plt.colorbar(cax, label="Encoding Value")
    plt.title("Sinusoidal Positional Encoding Matrix (Seq Length vs. Embedding Dimension)")
    plt.xlabel("Embedding Dimension (d_model)")
    plt.ylabel("Token Position (pos)")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved positional encoding heatmap to: {save_path}")

def main():
    print("=" * 72)
    print("TASK 3A: SCALED DOT-PRODUCT ATTENTION & POSITIONAL ENCODING")
    print("=" * 72)

    np.random.seed(42)
    tokens = ["The", "server", "crashed", "yesterday"]
    seq_len = len(tokens)
    d_model = 8

    # Simulated token embeddings + positional encoding
    token_embeddings = np.random.randn(seq_len, d_model)
    pe = get_sinusoidal_positional_encoding(seq_len=50, d_model=64)
    x = token_embeddings + get_sinusoidal_positional_encoding(seq_len, d_model)

    # Linear projections (simulated Q, K, V)
    W_q = np.random.randn(d_model, d_model)
    W_k = np.random.randn(d_model, d_model)
    W_v = np.random.randn(d_model, d_model)

    Q, K, V = x @ W_q, x @ W_k, x @ W_v

    # 1. Bidirectional (Encoder-style) Self-Attention
    output, weights = scaled_dot_product_attention(Q, K, V)
    print("\n[1] Encoder Self-Attention Weights (Rows = Query, Cols = Key):")
    header = f"{'Token':<12}" + "".join([f"{t:>12}" for t in tokens])
    print(header)
    for idx, tok in enumerate(tokens):
        row_str = "".join([f"{w:12.4f}" for w in weights[idx]])
        print(f"{tok:<12}{row_str}")

    # 2. Causal Masked (Decoder-style) Self-Attention
    causal_mask = np.tril(np.ones((seq_len, seq_len)))
    _, masked_weights = scaled_dot_product_attention(Q, K, V, mask=causal_mask)
    print("\n[2] Causal Masked Attention Weights (Future tokens blocked):")
    print(header)
    for idx, tok in enumerate(tokens):
        row_str = "".join([f"{w:12.4f}" for w in masked_weights[idx]])
        print(f"{tok:<12}{row_str}")

    # 3. Save Positional Encoding Visualization
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_img = os.path.join(script_dir, "positional_encoding.png")
    plot_positional_encoding(pe, output_img)
    print("=" * 72)

if __name__ == "__main__":
    main()