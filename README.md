# Transformer from Scratch: GPT-2 Control Flow & Core Components

## Overview
This project is an advanced conceptual exploration of Transformer architectures,
with a specific focus on **GPT-2**, a **decoder-only Transformer** model.

The goal of this work is not to train or reproduce GPT-2, but to **deeply understand
and implement its core architectural ideas** by studying the original research paper
*“Attention Is All You Need”* and translating those ideas into clean, standalone modules.

---

## Objectives
The objectives of this project are aligned with the Advanced Stage requirements:

- Understand how a Transformer works internally
- Visualize the **control flow of GPT-2**
- Implement **Multi-Head Self-Attention** as an independent module
- Implement **Positional Encoding** as an independent module
- Demonstrate architectural understanding rather than performance optimization

---

## GPT-2 Control Flow (Decoder-Only Transformer)

A hand-drawn control flow diagram is included to illustrate how GPT-2 processes input tokens.

### High-level flow:
1. Input tokens are converted into token embeddings
2. Positional information is added
3. Embeddings pass through multiple identical **decoder blocks**
4. Each decoder block contains:
   - Pre-layer normalization
   - Masked multi-head self-attention
   - Residual connections
   - Feed-forward network
5. Final hidden states are projected into vocabulary-sized logits
6. Softmax produces probabilities for next-token prediction

The diagram explicitly highlights **causal masking**, ensuring the model cannot
attend to future tokens during autoregressive generation.

📌 Diagram location:

diagrams/gpt2_control_flow.jpg


---

## Multi-Head Self-Attention Module

**File:** `attention.py`

This module provides a conceptual implementation of **Multi-Head Self-Attention**,
demonstrating how queries, keys, and values are computed, split into multiple heads,
and combined after scaled dot-product attention.

### Key Concepts Implemented:
- Linear projections to Queries, Keys, and Values
- Parallel attention heads
- Scaled dot-product attention
- Optional causal masking (decoder-only behavior)
- Concatenation and output projection

This implementation is intentionally framework-independent (NumPy-based) to
emphasize **clarity and architectural understanding** rather than performance.

---

## Positional Encoding Module

**File:** `positional_encoding.py`

This module implements **sinusoidal positional encoding** as described in the
original Transformer paper.

### Purpose:
Transformers process tokens in parallel and lack inherent sequence order awareness.
Positional encoding injects information about token position directly into embeddings.

### Key Features:
- Uses sine functions for even dimensions
- Uses cosine functions for odd dimensions
- Encodes relative and absolute positional information
- Allows generalization to sequence lengths not seen during training

> Note: GPT-2 uses learned positional embeddings.  
> This sinusoidal implementation is used here to clearly demonstrate the
> foundational idea introduced in the original research paper.

---

## Project Structure

transformer-from-scratch/
├── attention.py
├── positional_encoding.py
├── README.md
└── diagrams/
    └── gpt2_control_flow.jpg




---

## Design Philosophy

- **Understanding over optimization**
- **Clarity over completeness**
- **Architecture over accuracy**

This project prioritizes explaining *why* components exist and *how* they interact,
rather than achieving state-of-the-art performance.

---

## Conclusion

This work demonstrates a grounded understanding of Transformer architectures and
GPT-2’s decoder-only design. By combining a clear control flow diagram with
standalone implementations of attention and positional encoding, the project
shows how complex modern language models are built from a small number of
well-defined, composable ideas.

---

## Author
Akash Prakash  
B.Tech — Artificial Intelligence & Machine Learning