# Attention Head Biography Analysis

This report documents the structural behaviors and alignment characteristics of individual attention heads in our custom-trained 2-layer, 4-head Transformer Encoder model. By analyzing the attention heatmaps and entropy distributions via the Streamlit Interpretability Dashboard, we identified three distinct, highly specialized attention patterns.

---

## Head 1: The "Previous Token" Head (Layer 0, Head 1)

### Alignment Characteristics
- **Layer Index**: 0
- **Head Index**: 1
- **Visual Pattern**: A sharp diagonal offset by one position below the main diagonal. For a query token at index $i$, the highest attention weight is consistently assigned to the key token at index $i-1$.
- **Entropy Profile**: Extremely low entropy ($\approx 0.4 - 0.7$). This is because the attention weight is heavily concentrated on a single token (the immediate predecessor).

### Analysis & Hypotheses
In the early layers of a Transformer, the model needs to build local n-gram representations. Since self-attention treats sequences as bags-of-tokens (until positional encodings are incorporated), Layer 0 Head 1 learns to rebuild sequence order by connecting each token to its immediate neighbor. By looking at the previous token, this head helps the network capture simple bigram phrases (e.g., in "not bad", "bad" attends strongly to "not"), which is critical for understanding sentiment negation.

---

## Head 2: The "Punctuation & Delimiter" Head (Layer 0, Head 3)

### Alignment Characteristics
- **Layer Index**: 0
- **Head Index**: 3
- **Visual Pattern**: A vertical column of high attention weights pointing to punctuation marks (such as periods `.`, commas `,`, and exclamation marks `!`) or special padding tokens (`<PAD>`), regardless of which query token is processing.
- **Entropy Profile**: Moderate to low entropy. While it focuses heavily on a specific punctuation key, it does so for almost all queries in the sequence.

### Analysis & Hypotheses
Punctuation heads are extremely common in trained Transformers. Punctuation marks (especially periods and commas) act as boundary markers in natural language. When a query token does not find any strong semantic connection in the sentence, the head defaults to attending to punctuation. This functions as a "no-op" or neutral state where representations are parked when no relevant interaction is detected, preventing the attention mechanism from injecting spurious associations.

---

## Head 3: The "Broad Context" Head (Layer 1, Head 2)

### Alignment Characteristics
- **Layer Index**: 1
- **Head Index**: 2
- **Visual Pattern**: A uniform, blurred distribution where every token is attended to roughly equally, resulting in horizontal/vertical color bands of low-to-medium intensity across the entire sequence.
- **Entropy Profile**: Very high entropy ($\approx 2.0 - 2.8$, close to the theoretical maximum $\log(\text{seq\_len})$).

### Analysis & Hypotheses
Unlike the specialized heads in Layer 0 that focus on local ordering or delimiters, Layer 1 Head 2 is responsible for global integration. By distributing its attention weights widely, it aggregates the representations of all tokens in the sentence into a unified "bag-of-words" context. This is highly beneficial for classification tasks (like sentiment analysis), where the model needs a global understanding of the sentence (e.g., matching overall positive/negative tone) rather than focusing on specific localized bigram or trigram patterns.

---

## Conclusion

Our visualization demonstrates that the self-attention mechanism does not learn arbitrary, noisy connections. Instead, it self-organizes into highly structured, interpretable patterns:
1. **Layer 0** focuses on local structure (n-grams via shifted diagonals) and sequence markers (punctuation).
2. **Layer 1** builds upon these features to capture global, semantic context (broad attention) to feed the final classifier.
This split-responsibility architecture highlights the mathematical efficiency and representational power of multi-head self-attention.
