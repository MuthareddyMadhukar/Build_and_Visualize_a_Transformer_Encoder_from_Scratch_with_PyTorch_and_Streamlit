import math
import torch
import torch.nn as nn
import torch.nn.functional as F

def scaled_dot_product_attention(query, key, value, mask=None):
    """
    Computes Scaled Dot-Product Attention.
    Args:
        query: tensor of shape (batch, h, seq_len_q, d_k)
        key: tensor of shape (batch, h, seq_len_k, d_k)
        value: tensor of shape (batch, h, seq_len_k, d_v)
        mask: optional tensor of shape broadcastable to (batch, h, seq_len_q, seq_len_k)
    Returns:
        output: weighted values of shape (batch, h, seq_len_q, d_v)
        p_attn: attention weights of shape (batch, h, seq_len_q, seq_len_k)
    """
    d_k = query.size(-1)
    
    # Raw scores: query * key^T
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
    
    # Apply mask if present
    if mask is not None:
        scores = scores.masked_fill(mask == 0, -1e9)
        
    # Softmax to get probability distribution
    p_attn = F.softmax(scores, dim=-1)
    
    # Weighted sum of values
    output = torch.matmul(p_attn, value)
    
    return output, p_attn

class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention layer.
    """
    def __init__(self, d_model, h):
        super().__init__()
        assert d_model % h == 0, f"d_model ({d_model}) must be divisible by h ({h})"
        
        self.d_model = d_model
        self.h = h
        self.d_k = d_model // h
        
        # Projections
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        
        # Final output projection
        self.W_o = nn.Linear(d_model, d_model)
        
    def forward(self, query, key, value, mask=None):
        batch = query.size(0)
        
        # 1) Project and split into h heads
        # Shape: (batch, seq_len, h, d_k)
        q = self.W_q(query).view(batch, -1, self.h, self.d_k)
        k = self.W_k(key).view(batch, -1, self.h, self.d_k)
        v = self.W_v(value).view(batch, -1, self.h, self.d_k)
        
        # 2) Transpose to (batch, h, seq_len, d_k) for parallel attention
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        
        # 3) Apply scaled dot-product attention
        # output shape: (batch, h, seq_len, d_k)
        # attn_weights shape: (batch, h, seq_len, seq_len)
        x, attn_weights = scaled_dot_product_attention(q, k, v, mask=mask)
        
        # 4) Concatenate heads
        # Transpose back to (batch, seq_len, h, d_k) and reshape to (batch, seq_len, d_model)
        x = x.transpose(1, 2).contiguous().view(batch, -1, self.d_model)
        
        # 5) Final projection
        output = self.W_o(x)
        
        return output, attn_weights

class PositionalEncoding(nn.Module):
    """
    Positional Encoding module supporting Sinusoidal and Learned options.
    """
    def __init__(self, d_model, max_len=5000, method="sinusoidal", dropout=0.1):
        super().__init__()
        self.method = method.lower()
        self.dropout = nn.Dropout(p=dropout)
        
        if self.method == "sinusoidal":
            pe = torch.zeros(max_len, d_model)
            position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
            div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float) * -(math.log(10000.0) / d_model))
            
            pe[:, 0::2] = torch.sin(position * div_term)
            if d_model % 2 == 1:
                # Handle odd dimensions gracefully
                pe[:, 1::2] = torch.cos(position * div_term[:-1])
            else:
                pe[:, 1::2] = torch.cos(position * div_term)
                
            pe = pe.unsqueeze(0)  # Shape: (1, max_len, d_model)
            self.register_buffer('pe', pe)
        elif self.method == "learned":
            self.pe = nn.Embedding(max_len, d_model)
        else:
            raise ValueError(f"Unknown positional encoding method: {method}. Choose 'sinusoidal' or 'learned'.")
            
    def forward(self, x):
        # x shape: (batch, seq_len, d_model)
        seq_len = x.size(1)
        if self.method == "sinusoidal":
            # Slice pe up to seq_len and add to input
            x = x + self.pe[:, :seq_len, :]
        else:
            # Generate positional indices [0, 1, ..., seq_len-1]
            positions = torch.arange(0, seq_len, dtype=torch.long, device=x.device).unsqueeze(0)
            x = x + self.pe(positions)
            
        return self.dropout(x)

class EncoderLayer(nn.Module):
    """
    Single Transformer Encoder Layer using Pre-LN architecture:
    x = x + Dropout(Sublayer(LayerNorm(x)))
    """
    def __init__(self, d_model, h, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, h)
        
        # Position-wise Feed-Forward Network
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model)
        )
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        
    def forward(self, x, mask=None):
        # 1) Pre-LN Self-Attention
        norm_x = self.norm1(x)
        attn_out, attn_weights = self.self_attn(norm_x, norm_x, norm_x, mask=mask)
        x = x + self.dropout1(attn_out)
        
        # 2) Pre-LN Feed-Forward
        norm_x2 = self.norm2(x)
        ff_out = self.feed_forward(norm_x2)
        x = x + self.dropout2(ff_out)
        
        return x, attn_weights

class TransformerEncoder(nn.Module):
    """
    Transformer Encoder consisting of a stack of EncoderLayers.
    Accepts sequence representations and passes them through layers.
    Returns the final states and the attention weights from all layers.
    """
    def __init__(self, num_layers, d_model, h, d_ff, max_len=5000, positional_encoding_type="sinusoidal", dropout=0.1):
        super().__init__()
        self.pos_encoder = PositionalEncoding(d_model, max_len, positional_encoding_type, dropout)
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, h, d_ff, dropout) for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        
    def forward(self, x, mask=None):
        # x is assumed to be token embeddings of shape (batch, seq_len, d_model)
        x = self.pos_encoder(x)
        
        all_attention_weights = []
        for layer in self.layers:
            x, attn_weights = layer(x, mask=mask)
            all_attention_weights.append(attn_weights)
            
        x = self.norm(x)
        return x, all_attention_weights

class TransformerClassifier(nn.Module):
    """
    Wrapper around TransformerEncoder to perform classification (sentiment analysis).
    """
    def __init__(self, vocab_size, d_model, h, d_ff, num_layers, num_classes=2, max_len=128, positional_encoding_type="sinusoidal", dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.encoder = TransformerEncoder(
            num_layers=num_layers,
            d_model=d_model,
            h=h,
            d_ff=d_ff,
            max_len=max_len,
            positional_encoding_type=positional_encoding_type,
            dropout=dropout
        )
        self.classifier = nn.Linear(d_model, num_classes)
        
    def forward(self, x, mask=None):
        # x shape: (batch, seq_len)
        embeddings = self.embedding(x)
        
        # Transmit embeddings to encoder
        # encoder_out shape: (batch, seq_len, d_model)
        # attention_weights: list of length num_layers, each of shape (batch, h, seq_len, seq_len)
        encoder_out, attention_weights = self.encoder(embeddings, mask=mask)
        
        # Pool the outputs: here we take the mean pooling over seq_len
        # (ignoring padding can be done, but for simplicity a standard mean pool is highly effective)
        if mask is not None:
            # mask shape: (batch, 1, 1, seq_len) or (batch, 1, seq_len)
            # convert to (batch, seq_len, 1) to multiply with encoder_out
            float_mask = mask.squeeze(1).squeeze(1).unsqueeze(-1).float()  # (batch, seq_len, 1)
            sum_out = torch.sum(encoder_out * float_mask, dim=1)
            sum_mask = torch.clamp(torch.sum(float_mask, dim=1), min=1e-9)
            pooled = sum_out / sum_mask
        else:
            pooled = torch.mean(encoder_out, dim=1)
            
        logits = self.classifier(pooled)
        return logits, attention_weights
