# Conceptual implementation of Multi-Head Self-Attention
# for educational and architectural understanding

import numpy as np

class MultiHeadAttention:
    def __init__(self, d_model, num_heads):
        """
        d_model: total embedding dimension
        num_heads: number of attention heads
        """
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.d_model = d_model
        self.num_heads = num_heads
        self.depth = d_model // num_heads

        # Learnable projection matrices
        self.W_q = np.random.randn(d_model, d_model)
        self.W_k = np.random.randn(d_model, d_model)
        self.W_v = np.random.randn(d_model, d_model)
        self.W_o = np.random.randn(d_model, d_model)

    def split_heads(self, x):
        """
        Split the last dimension into (num_heads, depth)
        """
        seq_len = x.shape[0]
        x = x.reshape(seq_len, self.num_heads, self.depth)
        return x.transpose(1, 0, 2)  # (num_heads, seq_len, depth)

    def scaled_dot_product_attention(self, Q, K, V, mask=None):
        """
        Compute scaled dot-product attention
        """
        scores = np.matmul(Q, K.transpose(0, 2, 1))
        scores = scores / np.sqrt(self.depth)

        if mask is not None:
            scores += (mask * -1e9)

        weights = self.softmax(scores)
        output = np.matmul(weights, V)
        return output

    def softmax(self, x):
        exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=-1, keepdims=True)

    def forward(self, x, mask=None):
        """
        x: input embeddings (seq_len, d_model)
        """
        Q = x @ self.W_q
        K = x @ self.W_k
        V = x @ self.W_v

        Q = self.split_heads(Q)
        K = self.split_heads(K)
        V = self.split_heads(V)

        attention = self.scaled_dot_product_attention(Q, K, V, mask)

        # Concatenate heads
        attention = attention.transpose(1, 0, 2)
        seq_len = attention.shape[0]
        concat_attention = attention.reshape(seq_len, self.d_model)

        # Final linear projection
        output = concat_attention @ self.W_o
        return output