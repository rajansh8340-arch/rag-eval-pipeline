# Transformer Architecture: A Technical Overview

The Transformer architecture, introduced in the landmark paper "Attention Is All You Need" by Vaswani et al. (2017), revolutionized natural language processing by replacing recurrent mechanisms with self-attention. This document provides a detailed technical overview of its core components.

## Self-Attention Mechanism

The self-attention mechanism is the foundational building block of the Transformer. It allows each token in a sequence to attend to every other token, computing a weighted sum of value vectors based on the compatibility between query and key vectors. Formally, given input embeddings X, the mechanism computes three matrices: Queries (Q = X·Wq), Keys (K = X·Wk), and Values (V = X·Wv). The attention output is calculated as:

Attention(Q, K, V) = softmax(Q·K^T / √d_k) · V

where d_k is the dimensionality of the key vectors. The scaling factor √d_k prevents the dot products from growing too large, which would push the softmax into regions with extremely small gradients. Self-attention has O(n²) complexity with respect to sequence length, which is a key consideration for processing long documents.

## Multi-Head Attention

Multi-head attention extends self-attention by running multiple attention operations in parallel, each with different learned projection matrices. Instead of performing a single attention function with d_model-dimensional keys, values, and queries, multi-head attention projects them h times with different learned linear projections to d_k, d_k, and d_v dimensions respectively.

MultiHead(Q, K, V) = Concat(head_1, ..., head_h) · W_O
where head_i = Attention(Q·W_Qi, K·W_Ki, V·W_Vi)

This allows the model to jointly attend to information from different representation subspaces at different positions. For example, one head might capture syntactic relationships while another focuses on semantic similarity. The original Transformer uses h=8 parallel attention heads with d_k = d_v = d_model/h = 64.

## Positional Encoding

Since the Transformer contains no recurrence or convolution, it has no inherent notion of token order. Positional encoding injects sequence position information by adding position-dependent vectors to the input embeddings. The original paper uses sinusoidal positional encodings defined as:

PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))

where pos is the position and i is the dimension index. This encoding allows the model to learn to attend by relative positions, since for any fixed offset k, PE(pos+k) can be represented as a linear function of PE(pos). Modern variants like RoPE (Rotary Position Embedding) and ALiBi (Attention with Linear Biases) offer improved extrapolation to unseen sequence lengths.

## Encoder Architecture

The Transformer encoder consists of a stack of N identical layers (N=6 in the original model). Each encoder layer contains two sub-layers: (1) a multi-head self-attention mechanism, and (2) a position-wise fully connected feed-forward network. A residual connection wraps each sub-layer, followed by layer normalization: LayerNorm(x + Sublayer(x)). The encoder processes the entire input sequence in parallel, producing a sequence of continuous representations that capture contextual relationships between all tokens.

## Layer Normalization

Layer normalization is applied after each sub-layer in both the encoder and decoder stacks. Unlike batch normalization which normalizes across the batch dimension, layer normalization computes the mean and variance across the feature dimension for each individual sample. This makes it independent of batch size and well-suited for sequence processing. The normalization stabilizes training by reducing internal covariate shift and allows for higher learning rates. Pre-norm variants (applying normalization before the sub-layer rather than after) have become popular in modern implementations as they tend to be more stable during training.

## Feed-Forward Networks

Each encoder and decoder layer contains a fully connected feed-forward network applied independently to each position. This consists of two linear transformations with a ReLU activation in between:

FFN(x) = max(0, x·W1 + b1)·W2 + b2

The inner layer dimensionality is typically d_ff = 2048, four times the model dimension d_model = 512. Modern variants use GELU or SwiGLU activation functions instead of ReLU, which have shown improved performance. The feed-forward network acts as a form of key-value memory, storing factual knowledge learned during pre-training.

## Training and Optimization

Transformers are typically trained using the Adam optimizer with a custom learning rate schedule that includes a linear warmup phase followed by inverse square root decay. The original model uses label smoothing (ε = 0.1) during training, which prevents the model from becoming overconfident. Dropout is applied to attention weights and feed-forward outputs with rate p = 0.1. Training modern large-scale Transformers requires careful attention to numerical stability, gradient accumulation, and mixed-precision training techniques.

## Applications and Impact

The Transformer architecture has become the foundation for virtually all modern NLP systems. BERT (Bidirectional Encoder Representations from Transformers) uses only the encoder stack for tasks like classification, question answering, and named entity recognition. GPT (Generative Pre-trained Transformer) uses only the decoder stack for autoregressive language generation. T5 and BART use the full encoder-decoder architecture for sequence-to-sequence tasks like translation and summarization. Beyond NLP, Transformers have been adapted for computer vision (ViT), protein structure prediction (AlphaFold), and reinforcement learning (Decision Transformer).
