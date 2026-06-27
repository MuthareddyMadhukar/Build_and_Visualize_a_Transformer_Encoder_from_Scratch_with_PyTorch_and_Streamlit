# Build and Visualize a Transformer Encoder from Scratch

This repository contains a modular, from-scratch implementation of a PyTorch **Transformer Encoder** and an interactive **Streamlit Interpretability App** to visualize and analyze what individual self-attention heads learn.

By deliberately avoiding high-level abstractions (such as `torch.nn.MultiheadAttention`), this codebase implements the fundamental mathematical operations (scaled dot-product, multi-head projections, and sinusoidal/learned positional encodings) directly to demystify how attention mechanisms process sequence structure.

---

## Features

1. **Custom Transformer Components**:
   - Scaled Dot-Product Attention with padding masking.
   - Multi-Head Attention splitting inputs into parallel projections.
   - Positional Encodings supporting both deterministic Sinusoidal and Learned embedding strategies.
   - Pre-LN (Layer Normalization) EncoderLayer design.
2. **Robust Training Pipeline**:
   - Sentiment classification training loop with learning rate linear warmup and inverse square root decay.
   - Gradient clipping for stable convergence.
   - Attention weight snapshotting (Epoch 1 and Final Epoch) on reference batches.
   - Shannon entropy tracking: Computes the focus/specialization of each head across layers over time.
3. **Interactive Streamlit UI**:
   - **Attention Heatmaps**: Input a custom sentence and inspect how layers and heads distribute attention across tokens (represented as tick-labels).
   - **Entropy Dashboard**: Visualization of entropy trends and comparison of heads to identify specialized versus broad-context heads.
4. **Reproducible Environment**:
   - Fully containerized using Docker and Docker Compose with health checks.

---

## Project Structure

```
├── .env.example
├── app.py                      # Streamlit application entrypoint
├── Dockerfile                  # Container build recipe
├── docker-compose.yml          # Compose specification mapping port 8501
├── entrypoint.sh               # Container startup scripts to run verify/train if needed
├── model.py                    # Custom PyTorch Transformer components
├── requirements.txt            # Python dependencies
├── train.py                    # Training script with logging and metric extraction
├── verify_shapes.py            # Tensor shape validation script
├── logs/
│   └── training_metrics.csv    # Shannon entropy metrics logged per epoch/layer/head
├── models/
│   ├── final_model.pth         # Serialized model weights
│   ├── tokenizer_config.json   # Tokenizer description
│   └── vocab.json              # Custom vocabulary for offline fallback tokenization
├── reports/
│   └── attention_head_biography.md   # Written analysis of 3 specific attention heads
├── snapshots/
│   ├── epoch_1_weights.pt      # Reference attention weights from early training stage
│   └── final_epoch_weights.pt  # Reference attention weights from final training stage
└── verification/
    ├── attention_output.json   # Verified tensor shapes for attention
    └── encodings_output.json   # Verified tensor shapes for positional encodings
```

---

## Quick Start (with Docker Compose)

The easiest way to run the application is using Docker Compose. Make sure you have Docker installed.

1. **Build and start the container**:
   ```bash
   docker-compose up --build
   ```

2. **Access the application**:
   Open [http://localhost:8501](http://localhost:8501) in your browser.

3. **Check health status**:
   ```bash
   docker-compose ps
   ```

---

## Local Setup (without Docker)

If you prefer to run the codebase locally:

1. **Create and activate a virtual environment**:
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run shape verification**:
   ```bash
   python verify_shapes.py
   ```
   This generates `verification/attention_output.json` and `verification/encodings_output.json`.

4. **Run model training**:
   ```bash
   python train.py
   ```
   This trains the model, logs Shannon entropy to `logs/training_metrics.csv`, saves snapshots to `snapshots/`, and outputs `models/final_model.pth`.

5. **Start the Streamlit dashboard**:
   ```bash
   streamlit run app.py
   ```

---

## Mathematical Formulations

### Scaled Dot-Product Attention
$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$
Where the scaling factor $\sqrt{d_k}$ prevents the dot products from growing excessively large in high dimensions, stabilizing gradients.

### Shannon Entropy
$$H(\text{head}) = -\sum_{i} p_i \log_e(p_i)$$
Lower entropy shows that a head is focused tightly on individual tokens (e.g. delimiters or adjacent tokens), whereas higher entropy denotes broad, contextual integration.
