import torch
import bdh
import bdh_classifier

# Initialize model
config = bdh.BDHConfig(
    n_layer=6,
    n_embd=256,
    n_head=4,
    vocab_size=256,
    dropout=0.1
)
model = bdh_classifier.BDHClassifier(config, num_classes=2)

# Load the state dict
state_dict = torch.load("bdh_sst2_best.pth")

# Fix the keys by removing the '_orig_mod.' prefix
new_state_dict = {}
for k, v in state_dict.items():
    new_key = k.replace("_orig_mod.", "")
    new_state_dict[new_key] = v

# Load the fixed state dict
model.load_state_dict(new_state_dict)

# Load weights
# model.load_state_dict(torch.load("bdh_sst2_best.pth"))
model.eval()

device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = model.to(device)  # <--- Add this line!


def predict_sentiment(model, text, device='cuda'):
    # Encode text
    byte_array = bytearray(text.encode('utf-8'))[:256]
    byte_array.extend([0] * (256 - len(byte_array)))

    inputs = torch.tensor(byte_array, dtype=torch.long).unsqueeze(0).to(device)

    # Predict
    with torch.no_grad():
        logits, _ = model(inputs)
        probs = torch.softmax(logits, dim=-1)
        pred = torch.argmax(logits, dim=-1).item()

    labels = ["negative", "positive"]
    return labels[pred], probs[0].cpu().numpy()


# Example usage
sentiment, probs = predict_sentiment(model, "This movie was fantastic!")
print(f"Sentiment: {sentiment}")
print(f"Confidence: {probs[1]:.3f}")