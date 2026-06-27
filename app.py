import os
import json
import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

# Set Streamlit Page Configuration for a premium look
st.set_page_config(
    page_title="Transformer Interpretability Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for glassmorphism and modern UI styling
st.markdown("""
<style>
    .main {
        background-color: #0f111a;
        color: #e6edf3;
    }
    .stApp {
        background: radial-gradient(circle at 50% 50%, #161925 0%, #0b0d13 100%);
    }
    h1, h2, h3 {
        font-family: 'Outfit', 'Inter', sans-serif;
        font-weight: 700;
        background: linear-gradient(90deg, #4facfe 0%, #00f2fe 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .reportview-container .main .block-container {
        padding-top: 2rem;
    }
    .stSidebar {
        background-color: #11131c !important;
        border-right: 1px solid #222533;
    }
    .stButton>button {
        background: linear-gradient(135deg, #00f2fe 0%, #4facfe 100%);
        color: white;
        font-weight: bold;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 2rem;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 15px rgba(79, 172, 254, 0.4);
        color: white;
    }
    .metric-card {
        background: rgba(30, 34, 51, 0.6);
        border: 1px solid #2d3142;
        border-radius: 12px;
        padding: 1.5rem;
        backdrop-filter: blur(10px);
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# 1. Simple Tokenizer Fallback Class (matching train.py)
class SimpleTokenizer:
    def __init__(self, vocab):
        self.vocab = vocab
        self.inv_vocab = {v: k for k, v in vocab.items()}
        self.pad_token_id = vocab.get("<PAD>", 0)
        self.unk_token_id = vocab.get("<UNK>", 1)
        
    def __call__(self, texts, padding=True, truncation=True, max_length=128, return_tensors="pt"):
        input_ids = []
        attention_masks = []
        for text in texts:
            cleaned = text.lower()
            for char in [".", ",", "!", "?", "-", "(", ")", "\"", "'"]:
                cleaned = cleaned.replace(char, f" {char} ")
            words = cleaned.split()
            
            ids = [self.vocab.get(w, self.unk_token_id) for w in words]
            if truncation and len(ids) > max_length:
                ids = ids[:max_length]
            
            mask = [1] * len(ids)
            if padding and len(ids) < max_length:
                padding_len = max_length - len(ids)
                ids += [self.pad_token_id] * padding_len
                mask += [0] * padding_len
                
            input_ids.append(ids)
            attention_masks.append(mask)
            
        if return_tensors == "pt":
            return {
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "attention_mask": torch.tensor(attention_masks, dtype=torch.long)
            }
        return {
            "input_ids": input_ids,
            "attention_mask": attention_masks
        }
        
    def convert_ids_to_tokens(self, ids):
        if torch.is_tensor(ids):
            ids = ids.tolist()
        return [self.inv_vocab.get(idx, "<UNK>") for idx in ids]

# 2. Caching model and tokenizer loading
@st.cache_resource
def load_model_and_tokenizer():
    model_path = "models/final_model.pth"
    config_path = "models/tokenizer_config.json"
    vocab_path = "models/vocab.json"
    
    if not os.path.exists(model_path):
        return None, None, None
        
    # Load tokenizer config
    with open(config_path, "r") as f:
        config = json.load(f)
        
    if config.get("is_hf", False):
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(config["model_name"])
        vocab_size = tokenizer.vocab_size
    else:
        with open(vocab_path, "r") as f:
            vocab = json.load(f)
        tokenizer = SimpleTokenizer(vocab)
        vocab_size = len(vocab)
        
    # Model parameters
    d_model = 128
    h = 4
    d_ff = 256
    num_layers = 2
    max_len = 64
    
    # Import model architecture
    from model import TransformerClassifier
    
    model = TransformerClassifier(
        vocab_size=vocab_size,
        d_model=d_model,
        h=h,
        d_ff=d_ff,
        num_layers=num_layers,
        num_classes=2,
        max_len=max_len,
        positional_encoding_type="sinusoidal",
        dropout=0.0
    )
    
    # Load state dict
    model.load_state_dict(torch.load(model_path, map_location=torch.device("cpu")))
    model.eval()
    
    return model, tokenizer, config

# Header Title
st.title("🧠 Transformer Interpretability Dashboard")
st.write("Demystifying Self-Attention from the ground up: Visualize weights and head behaviors.")

# Load resource
model, tokenizer, config = load_model_and_tokenizer()

if model is None:
    st.warning("⚠️ Model files not found! Please run the training pipeline first using `python train.py` to generate the weights.")
else:
    # Sidebar selection
    st.sidebar.header("🕹️ Controls")
    
    # Select Layer and Head
    num_layers = 2
    num_heads = 4
    selected_layer = st.sidebar.selectbox("Select Layer to Inspect", list(range(num_layers)), index=0)
    selected_head = st.sidebar.selectbox("Select Attention Head", list(range(num_heads)), index=0)
    
    # Sidebar information
    st.sidebar.markdown("---")
    st.sidebar.subheader("💡 Model Overview")
    st.sidebar.markdown(f"""
    - **Architecture**: Transformer Encoder
    - **Layers**: {num_layers}
    - **Heads**: {num_heads} (head dimension = 32)
    - **Model Dimension**: 128
    - **Vocabulary Size**: {model.embedding.num_embeddings}
    """)
    
    # Form for text input
    st.subheader("🔍 Attention Matrix Heatmap")
    st.write("Submit a sentence to analyze how individual attention heads process context.")
    
    with st.form("inference_form"):
        user_input = st.text_input("Enter text to analyze:", value="this movie is amazing")
        submitted = st.form_submit_button("Compute Self-Attention")
        
    if submitted or user_input:
        # Run inference
        # Simple tokenization for inference
        encoding = tokenizer([user_input], padding=True, truncation=True, max_length=64, return_tensors="pt")
        input_ids = encoding["input_ids"]
        attention_mask = encoding["attention_mask"]
        
        # Convert inputs to actual token strings
        tokens = tokenizer.convert_ids_to_tokens(input_ids[0])
        # Find index of padding tokens to trim visualization
        pad_id = tokenizer.pad_token_id if hasattr(tokenizer, 'pad_token_id') else 0
        real_tokens_count = (input_ids[0] != pad_id).sum().item()
        
        # Trim padding for clearer visualization
        tokens = tokens[:real_tokens_count]
        
        # Create mask of shape (batch, 1, 1, seq_len)
        mask = attention_mask.unsqueeze(1).unsqueeze(2)
        
        with torch.no_grad():
            logits, attention_weights = model(input_ids, mask=mask)
            probabilities = torch.softmax(logits, dim=-1).squeeze(0)
            predicted_class = torch.argmax(probabilities).item()
            
        # Get attention weights for selected layer/head
        # layer_weights shape: (1, h, seq_len, seq_len) -> squeeze to (h, seq_len, seq_len)
        weights = attention_weights[selected_layer][0, selected_head, :real_tokens_count, :real_tokens_count].numpy()
        
        # Display Prediction results
        col1, col2 = st.columns([1, 3])
        with col1:
            st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
            st.write("**Prediction Results**")
            sentiment = "POSITIVE 🟢" if predicted_class == 1 else "NEGATIVE 🔴"
            st.write(f"Predicted Sentiment: **{sentiment}**")
            st.write(f"Confidence: **{probabilities[predicted_class]:.2%}**")
            st.markdown("</div>", unsafe_allow_html=True)
            
        # Plot Heatmap inside the data-testid container
        st.markdown('<div data-testid="attention-heatmap-container">', unsafe_allow_html=True)
        
        fig, ax = plt.subplots(figsize=(8, 6.5))
        sns.heatmap(
            weights, 
            xticklabels=tokens, 
            yticklabels=tokens, 
            annot=True, 
            fmt=".2f", 
            cmap="viridis", 
            cbar=True,
            ax=ax,
            cbar_kws={'label': 'Attention Weight'}
        )
        ax.set_title(f"Layer {selected_layer} | Head {selected_head} Attention Weights", fontsize=14, pad=15)
        ax.set_xlabel("Key Tokens", fontsize=12)
        ax.set_ylabel("Query Tokens", fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        
        st.pyplot(fig)
        st.markdown('</div>', unsafe_allow_html=True)
        
    st.markdown("---")
    
    # 3. Entropy Dashboard Section
    st.subheader("📊 Attention Entropy Dashboard")
    st.write("Understand the focus of individual heads across epochs. Lower entropy indicates a highly specialized head (e.g. attending only to punctuation or next tokens), while higher entropy indicates broad contextual sharing.")
    
    metrics_path = "logs/training_metrics.csv"
    if os.path.exists(metrics_path):
        df_metrics = pd.read_csv(metrics_path)
        
        # Wrapped in the required container testid
        st.markdown('<div data-testid="entropy-dashboard-container">', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("##### Entropy Trends Over Epochs")
            # Grouping to plot
            # Let's create a combined head label
            df_metrics['Head Label'] = df_metrics.apply(lambda r: f"L{int(r['layer'])} H{int(r['head'])}", axis=1)
            
            # Simple pivot for line chart
            pivot_df = df_metrics.pivot(index='epoch', columns='Head Label', values='attention_entropy')
            st.line_chart(pivot_df)
            
        with col2:
            st.write("##### Final Epoch Attention Entropy Comparison")
            final_epoch = df_metrics['epoch'].max()
            df_final = df_metrics[df_metrics['epoch'] == final_epoch]
            
            # Matplotlib bar plot for visual richness
            fig_bar, ax_bar = plt.subplots(figsize=(8, 4.5))
            sns.barplot(
                data=df_final, 
                x='Head Label', 
                y='attention_entropy', 
                hue='layer',
                palette='coolwarm',
                ax=ax_bar
            )
            ax_bar.set_title(f"Attention Entropy (Epoch {final_epoch})", fontsize=12)
            ax_bar.set_ylabel("Shannon Entropy", fontsize=10)
            ax_bar.set_xlabel("Attention Head", fontsize=10)
            ax_bar.set_ylim(0, np.log(max_len) + 0.5)
            # Add uniform distribution reference line (log(seq_len) is maximum possible entropy)
            max_entropy = np.log(12)  # reference for sequence of length 12
            ax_bar.axhline(max_entropy, color='red', linestyle='--', alpha=0.5, label='Uniform (Len 12)')
            ax_bar.legend()
            plt.tight_layout()
            
            st.pyplot(fig_bar)
            
        st.write("##### Training Metrics Logs")
        st.dataframe(df_metrics, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.warning("⚠️ Training metrics file `logs/training_metrics.csv` not found. Complete training to view the entropy dashboard.")
