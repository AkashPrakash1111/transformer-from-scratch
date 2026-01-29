import numpy as np

class PositionalEncoding:
    def __init__(self, d_model, max_len=5000):
        """
        d_model: embedding dimension
        max_len: maximum sequence length
        """
        self.d_model = d_model

        # Create positional encoding matrix
        pe = np.zeros((max_len, d_model))
        position = np.arange(0, max_len).reshape(-1, 1)

        div_term = np.exp(
            np.arange(0, d_model, 2) * (-np.log(10000.0) / d_model)
        )

        pe[:, 0::2] = np.sin(position * div_term)
        pe[:, 1::2] = np.cos(position * div_term)

        self.pe = pe

    def forward(self, x):
        """
        x: input embeddings (seq_len, d_model)
        """
        seq_len = x.shape[0]
        return x + self.pe[:seq_len]