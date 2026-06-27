import os
import json
import torch
from model import MultiHeadAttention, PositionalEncoding

def main():
    # Make sure verification directory exists
    os.makedirs("verification", exist_ok=True)
    
    # 1. Verify Attention Shapes
    # Input tensor of shape (batch_size, seq_len, d_model)
    # The specification says input_shape: [1, 10, 128], output_shape: [1, 10, 128], attention_weights_shape: [1, 4, 10, 10]
    # This aligns with d_model = 128, heads = 4.
    x_attn = torch.randn(1, 10, 128)
    mha = MultiHeadAttention(d_model=128, h=4)
    out_attn, weights_attn = mha(x_attn, x_attn, x_attn)
    
    attention_output = {
        "input_shape": list(x_attn.shape),
        "output_shape": list(out_attn.shape),
        "attention_weights_shape": list(weights_attn.shape)
    }
    
    with open("verification/attention_output.json", "w") as f:
        json.dump(attention_output, f, indent=2)
    print("attention_output.json written:", attention_output)
    
    # 2. Verify Encodings Shapes
    # Input tensor of shape (batch_size, seq_len, d_model) = (1, 20, 128)
    x_enc = torch.randn(1, 20, 128)
    
    pos_sin = PositionalEncoding(d_model=128, max_len=100, method="sinusoidal", dropout=0.0)
    pos_lrn = PositionalEncoding(d_model=128, max_len=100, method="learned", dropout=0.0)
    
    out_sin = pos_sin(x_enc)
    out_lrn = pos_lrn(x_enc)
    
    encodings_output = {
        "sinusoidal_encoding_shape": list(out_sin.shape),
        "learned_encoding_shape": list(out_lrn.shape)
    }
    
    with open("verification/encodings_output.json", "w") as f:
        json.dump(encodings_output, f, indent=2)
    print("encodings_output.json written:", encodings_output)

if __name__ == "__main__":
    main()
