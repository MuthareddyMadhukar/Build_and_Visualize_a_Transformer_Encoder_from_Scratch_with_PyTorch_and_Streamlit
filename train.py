import os
import csv
import math
import random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from model import TransformerClassifier

# 1. Custom Dataset Class
class SentimentDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len
        
    def __len__(self):
        return len(self.texts)
        
    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]
        
        # Tokenize
        encoding = self.tokenizer([text], padding=True, truncation=True, max_length=self.max_len, return_tensors="pt")
        
        # Extract tensors and squeeze batch dimension
        input_ids = encoding["input_ids"].squeeze(0)
        attention_mask = encoding["attention_mask"].squeeze(0)
        
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "label": torch.tensor(label, dtype=torch.long)
        }

# 2. Simple Tokenizer Fallback Class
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
            # Basic tokenization: lowercase, insert spaces around punctuation, split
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

# 3. Learning Rate warmup function
def get_lr_factor(step, warmup_steps):
    if step == 0:
        return 0.0
    if step <= warmup_steps:
        return float(step) / float(max(1, warmup_steps))
    return (float(warmup_steps) / float(step)) ** 0.5

def main():
    # Set random seeds for reproducibility
    random.seed(42)
    torch.manual_seed(42)
    
    # Create output directories
    os.makedirs("models", exist_ok=True)
    os.makedirs("snapshots", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    
    # 4. Prepare Dataset
    train_texts, train_labels = [], []
    val_texts, val_labels = [], []
    tokenizer = None
    vocab_size = 0
    is_hf = False
    
    # Try loading from Hugging Face
    try:
        from datasets import load_dataset
        from transformers import AutoTokenizer
        print("Attempting to load DistilBERT tokenizer and SST-2 dataset from Hugging Face...")
        
        # Load tokenizer
        hf_tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
        
        # Load dataset
        dataset = load_dataset("glue", "sst2")
        
        # Get raw texts
        train_texts = [x["sentence"] for x in dataset["train"]][:1000]
        train_labels = [x["label"] for x in dataset["train"]][:1000]
        val_texts = [x["sentence"] for x in dataset["validation"]][:200]
        val_labels = [x["label"] for x in dataset["validation"]][:200]
        
        tokenizer = hf_tokenizer
        vocab_size = hf_tokenizer.vocab_size
        is_hf = True
        
        # Save info that we are using Hugging Face
        import json
        with open("models/tokenizer_config.json", "w") as f:
            json.dump({"is_hf": True, "model_name": "distilbert-base-uncased"}, f, indent=2)
            
        print("Successfully loaded HF datasets and tokenizer.")
        
    except Exception as e:
        print(f"Hugging Face load failed (Error: {e}). Falling back to local offline dataset...")
        
        # Define local offline toy sentiment dataset
        toy_data = [
            ("i love this movie", 1),
            ("this film is amazing and wonderful", 1),
            ("i really liked the acting and the plot", 1),
            ("a masterpiece of modern cinema", 1),
            ("highly recommended for everyone", 1),
            ("truly a spectacular show", 1),
            ("great performance by the lead actor", 1),
            ("beautiful cinematography and direction", 1),
            ("i absolutely loved this film", 1),
            ("best movie of the year", 1),
            ("i hate this movie", 0),
            ("this film is terrible and boring", 0),
            ("the plot makes no sense at all", 0),
            ("waste of time and money", 0),
            ("do not watch this film", 0),
            ("acting was awful and writing was poor", 0),
            ("worst movie i have ever seen", 0),
            ("very disappointing and slow", 0),
            ("i disliked the ending completely", 0),
            ("horrible direction and bad script", 0),
        ]
        
        # Augment dataset to ensure training runs stably
        augmented_data = []
        for _ in range(50):
            for text, label in toy_data:
                # Add slight noise or keep text
                augmented_data.append((text, label))
                
        random.shuffle(augmented_data)
        
        train_len = int(len(augmented_data) * 0.8)
        train_data = augmented_data[:train_len]
        val_data = augmented_data[train_len:]
        
        train_texts = [x[0] for x in train_data]
        train_labels = [x[1] for x in train_data]
        val_texts = [x[0] for x in val_data]
        val_labels = [x[1] for x in val_data]
        
        # Build vocabulary from training text
        vocab = {"<PAD>": 0, "<UNK>": 1}
        for text in train_texts:
            cleaned = text.lower()
            for char in [".", ",", "!", "?", "-", "(", ")", "\"", "'"]:
                cleaned = cleaned.replace(char, f" {char} ")
            words = cleaned.split()
            for w in words:
                if w not in vocab:
                    vocab[w] = len(vocab)
                    
        vocab_size = len(vocab)
        tokenizer = SimpleTokenizer(vocab)
        is_hf = False
        
        # Save offline vocab and configuration
        import json
        with open("models/tokenizer_config.json", "w") as f:
            json.dump({"is_hf": False, "vocab_file": "vocab.json"}, f, indent=2)
        with open("models/vocab.json", "w") as f:
            json.dump(vocab, f, indent=2)
            
        print(f"Generated local vocabulary of size {vocab_size} and saved to models/vocab.json")

    # 5. Create PyTorch Datasets and Dataloaders
    max_len = 64  # shorter length to speed up and keep matrices small
    train_dataset = SentimentDataset(train_texts, train_labels, tokenizer, max_len=max_len)
    val_dataset = SentimentDataset(val_texts, val_labels, tokenizer, max_len=max_len)
    
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
    
    # 6. Instantiate the Model
    # Embedding dim: 128, heads: 4 (each head dim = 32), FF dim: 256, encoder layers: 2
    d_model = 128
    h = 4
    d_ff = 256
    num_layers = 2
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    model = TransformerClassifier(
        vocab_size=vocab_size,
        d_model=d_model,
        h=h,
        d_ff=d_ff,
        num_layers=num_layers,
        num_classes=2,
        max_len=max_len,
        positional_encoding_type="sinusoidal",
        dropout=0.1
    ).to(device)
    
    # 7. Optimizer & Scheduler Configuration
    base_lr = 5e-4
    optimizer = optim.AdamW(model.parameters(), lr=base_lr, weight_decay=0.01)
    criterion = nn.CrossEntropyLoss()
    
    # Warmup and step configurations
    epochs = 2
    total_steps = len(train_loader) * epochs
    warmup_steps = int(total_steps * 0.1)  # 10% warmup
    if warmup_steps == 0:
        warmup_steps = 5
        
    print(f"Total steps: {total_steps}, Warmup steps: {warmup_steps}")
    
    # Fixed reference batch for attention snapshots (e.g. 4 samples)
    ref_sentences = [
        "this movie is amazing",
        "this film is terrible",
        "i really liked the acting and script",
        "waste of time and money"
    ]
    ref_encoding = tokenizer(ref_sentences, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    ref_input_ids = ref_encoding["input_ids"].to(device)
    # create matching mask of shape (batch, 1, 1, seq_len)
    ref_attention_mask = ref_encoding["attention_mask"].to(device)
    ref_mask_expanded = ref_attention_mask.unsqueeze(1).unsqueeze(2)  # (batch, 1, 1, seq_len)
    
    # Open CSV for metrics logging
    csv_file = open("logs/training_metrics.csv", "w", newline="")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["epoch", "layer", "head", "attention_entropy"])
    
    global_step = 0
    
    # 8. Training Loop
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0
        correct_preds = 0
        total_preds = 0
        
        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)
            
            # Pre-LN classification expects masks of shape (batch, 1, 1, seq_len) for attention
            mask = attention_mask.unsqueeze(1).unsqueeze(2)  # broadcast to (batch, 1, 1, seq_len)
            
            optimizer.zero_grad()
            
            # Forward pass
            logits, _ = model(input_ids, mask=mask)
            
            # Loss and accuracy
            loss = criterion(logits, labels)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            # Learning rate schedule update
            global_step += 1
            lr = base_lr * get_lr_factor(global_step, warmup_steps)
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr
                
            optimizer.step()
            
            total_loss += loss.item()
            _, preds = torch.max(logits, dim=1)
            correct_preds += torch.sum(preds == labels).item()
            total_preds += labels.size(0)
            
        train_loss = total_loss / len(train_loader)
        train_acc = correct_preds / total_preds
        print(f"Epoch {epoch}/{epochs} | Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | LR: {lr:.6f}")
        
        # 9. Evaluation phase
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0
        
        # Track average attention entropy across validation set
        # We accumulate the sum of entropies and the counts for division
        epoch_entropies = {l: {hd: 0.0 for hd in range(h)} for l in range(num_layers)}
        total_real_tokens = 0
        
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["label"].to(device)
                
                mask = attention_mask.unsqueeze(1).unsqueeze(2)
                logits, attention_weights = model(input_ids, mask=mask)
                
                loss = criterion(logits, labels)
                val_loss += loss.item()
                
                _, preds = torch.max(logits, dim=1)
                val_correct += torch.sum(preds == labels).item()
                val_total += labels.size(0)
                
                # Compute Shannon entropy per layer and head for active tokens
                # attention_mask shape: (batch, seq_len)
                # attention_weights is list of layers, each tensor of shape: (batch, h, seq_len, seq_len)
                batch_real_tokens = attention_mask.sum().item()
                total_real_tokens += batch_real_tokens
                
                for l in range(num_layers):
                    # shape: (batch, h, seq_len, seq_len)
                    layer_weights = attention_weights[l]
                    for hd in range(h):
                        # p shape: (batch, seq_len, seq_len)
                        p = layer_weights[:, hd, :, :]
                        
                        # Shannon entropy: -sum(p * log(p)) over key tokens (last dimension)
                        entropy = -torch.sum(p * torch.log(p + 1e-9), dim=-1)  # shape: (batch, seq_len)
                        
                        # Zero out entropy for padding tokens in the query
                        masked_entropy = entropy * attention_mask
                        
                        # Add to accumulator
                        epoch_entropies[l][hd] += masked_entropy.sum().item()
                        
            # Normalize and log metrics
            for l in range(num_layers):
                for hd in range(h):
                    # Average entropy over all real (non-pad) tokens in the dataset
                    avg_ent = epoch_entropies[l][hd] / max(1, total_real_tokens)
                    csv_writer.writerow([epoch, l, hd, avg_ent])
                    print(f"  [Eval] Layer {l} Head {hd} | Shannon Entropy: {avg_ent:.4f}")
            
            # Save snapshots on reference batch
            _, ref_weights = model(ref_input_ids, mask=ref_mask_expanded)
            # Move reference weights to CPU for clean storage
            ref_weights_cpu = [w.cpu() for w in ref_weights]
            
            if epoch == 1:
                torch.save(ref_weights_cpu, "snapshots/epoch_1_weights.pt")
                print("Saved early attention states to snapshots/epoch_1_weights.pt")
            if epoch == epochs:
                torch.save(ref_weights_cpu, "snapshots/final_epoch_weights.pt")
                print("Saved finalized attention states to snapshots/final_epoch_weights.pt")
                
        val_epoch_loss = val_loss / len(val_loader)
        val_epoch_acc = val_correct / val_total
        print(f"Epoch {epoch}/{epochs} | Val Loss: {val_epoch_loss:.4f} | Val Acc: {val_epoch_acc:.4f}")
        
    csv_file.close()
    
    # 10. Save the final model weights and configs
    torch.save(model.state_dict(), "models/final_model.pth")
    print("Saved final model state to models/final_model.pth")
    
if __name__ == "__main__":
    main()
