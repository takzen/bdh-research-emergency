# BDH Classification Training - Implementation Guide

## Overview

The BDH training pipeline has been updated to support binary sentiment classification on the SST-2 dataset. The model trains from scratch on the classification task using byte-level tokenization.

## Files Modified/Created

### New Files
- **`bdh_classifier.py`**: Classification wrapper for the BDH model
  - Wraps BDH as a feature extractor
  - Adds linear classification head (256 → 2 classes)
  - Implements mean pooling over sequence dimension
  - Handles classification loss computation

### Modified Files
- **`train.py`**: Complete rewrite for classification training
  - Loads SST-2 dataset from HuggingFace
  - Implements byte-level text encoding
  - Training loop with classification metrics
  - Validation evaluation with accuracy tracking
  - Confusion matrix and classification report
  - Sample prediction display

- **`requirements.txt`**: Added dependencies
  - `datasets>=2.0.0` for SST-2 loading
  - `scikit-learn>=1.0.0` for metrics

## Model Architecture

### BDHClassifier Structure
```
Input Text → Byte-level Encoding → BDH Core → Mean Pooling → Linear Head → Logits
             (max 256 tokens)      (6 layers)   (256-dim)     (256→2)     (2 classes)
```

### Configuration
- **Model Size**: ~25M parameters (same as original BDH)
- **Architecture**: 6 layers, 256 embedding dim, 4 attention heads
- **Vocab Size**: 256 (byte-level)
- **Max Sequence Length**: 256 tokens
- **Output Classes**: 2 (negative/positive sentiment)

## Training Configuration

### Hyperparameters
```python
BLOCK_SIZE = 256          # Maximum sequence length
BATCH_SIZE = 32           # Training batch size
MAX_ITERS = 3000          # Total training iterations
LEARNING_RATE = 3e-4      # AdamW learning rate
WEIGHT_DECAY = 0.1        # L2 regularization
LOG_FREQ = 100            # Log every N steps
EVAL_FREQ = 200           # Evaluate every N steps
CHECKPOINT_FREQ = 1000    # Save checkpoint every N steps
```

### Training Features
- **Mixed Precision**: Automatic FP16/BF16 based on hardware
- **Model Compilation**: Optional `torch.compile` for speedup
- **Gradient Scaling**: For stable FP16 training
- **Best Model Saving**: Tracks best validation accuracy

## Dataset: SST-2

### Statistics
- **Training Set**: 67,349 examples
- **Validation Set**: 872 examples
- **Task**: Binary sentiment classification
- **Labels**: 0 (negative), 1 (positive)

### Data Processing
1. Text is encoded to bytes using UTF-8
2. Byte sequences are truncated to 256 or padded with zeros
3. Each sequence is converted to PyTorch tensor
4. Batches are created by random sampling

## Usage

### 1. Install Dependencies
```bash
# Using pip
pip install -r requirements.txt

# Or using uv (recommended)
uv pip install -r requirements.txt
```

### 2. Run Training
```bash
# Default configuration (3000 iterations)
python train.py

# Custom configuration
python train.py --max_iters 5000 --batch_size 16 --learning_rate 1e-3

# Quick test run
python train.py --max_iters 100 --batch_size 4
```

### 3. Command Line Arguments
- `--max_iters`: Maximum training iterations (default: 3000)
- `--batch_size`: Batch size for training (default: 32)
- `--learning_rate`: Learning rate (default: 3e-4)

## Output Files

### During Training
- `bdh_sst2_best.pth`: Best model based on validation accuracy
- `bdh_sst2_checkpoint_N.pth`: Checkpoints at intervals

### After Training
- `bdh_sst2_final.pth`: Final model after all iterations

## Monitoring Training

### Console Output
The training script provides:
- **Every 100 steps**: Training loss and accuracy
- **Every 200 steps**: Validation accuracy and loss
- **Every 1000 steps**: Sample predictions from validation set
- **End of training**: Full confusion matrix and classification report

### Example Output
```
Step: 100/3000 | loss: 0.6234 | train_acc: 0.6875

--- Evaluating at step 200 ---
Validation accuracy: 0.7156 | Validation loss: 0.5789
New best validation accuracy: 0.7156
```

## Evaluation Metrics

### Tracked Metrics
1. **Training Loss**: Cross-entropy loss on training batches
2. **Training Accuracy**: Accuracy on current training batch
3. **Validation Accuracy**: Accuracy on full validation set
4. **Validation Loss**: Average loss on validation set

### Final Evaluation
- **Confusion Matrix**: Shows true vs predicted labels
- **Classification Report**: Precision, recall, F1 per class
- **Sample Predictions**: 10 random examples with predictions

## Model Loading

### Load Trained Model
```python
import torch
import bdh
import bdh_classifier

# Initialize model
config = bdh.BDHConfig(
    n_layer=6,
    n_embd=256,
    n_head=4,
    vocab_size=256,
    block_size=256,
    dropout=0.1
)
model = bdh_classifier.BDHClassifier(config, num_classes=2)

# Load weights
model.load_state_dict(torch.load("bdh_sst2_best.pth"))
model.eval()
```

### Make Predictions
```python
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
```

## Implementation Details

### BDHClassifier Forward Pass
1. **Embedding**: Text bytes → BDH embeddings
2. **Layer Norm**: Normalize embeddings
3. **6x BDH Layers**: 
   - Project to conceptual space
   - Apply ReLU activation
   - Linear attention with RoPE
   - Modulation and residual connections
4. **Mean Pooling**: Average over sequence dimension
5. **Classification Head**: Linear layer to 2 classes
6. **Loss**: Cross-entropy with true labels

### Key Differences from Language Modeling
| Aspect | Language Model | Classification |
|--------|---------------|----------------|
| Task | Next token prediction | Sentiment classification |
| Output | Logits per vocab token | Logits per class |
| Pooling | None (per-token) | Mean over sequence |
| Loss | Cross-entropy (per token) | Cross-entropy (per example) |
| Evaluation | Perplexity, generation | Accuracy, F1 score |

## Expected Performance

### Training Time
- **GPU (RTX 3090)**: ~15-20 minutes for 3000 iterations
- **CPU**: ~2-3 hours for 3000 iterations

### Accuracy Expectations
- **Baseline (random)**: 50%
- **Expected after training**: 75-85% validation accuracy
- **SOTA (pre-trained models)**: 93-95% validation accuracy

Note: Training from scratch on SST-2 typically achieves lower accuracy than pre-trained models. For better performance, consider:
1. Pre-training on a large corpus
2. Increasing model size
3. Training for more iterations
4. Hyperparameter tuning

## Troubleshooting

### Out of Memory
- Reduce `BATCH_SIZE` (try 16 or 8)
- Reduce `BLOCK_SIZE` (try 128)
- Disable `torch.compile`

### Poor Accuracy
- Train for more iterations (`--max_iters 5000`)
- Adjust learning rate (`--learning_rate 1e-3`)
- Check if loss is decreasing

### Slow Training
- Enable `USE_COMPILE = True` in train.py
- Use GPU if available
- Increase batch size if memory allows

## Next Steps

### Potential Improvements
1. **Pre-training**: Train on language modeling first, then fine-tune
2. **Better Pooling**: Use [CLS] token or attention-based pooling
3. **Data Augmentation**: Back-translation, synonym replacement
4. **Regularization**: Increase dropout, add label smoothing
5. **Ensemble**: Train multiple models and average predictions

### Extension Ideas
1. Multi-class classification (AG News, TREC)
2. Multi-label classification
3. Regression tasks (STS-B)
4. Cross-lingual transfer
5. Few-shot learning experiments

## References

- SST-2 Dataset: Stanford Sentiment Treebank v2
- BDH Architecture: Dragon Hatchling model
- Evaluation: GLUE Benchmark metrics

