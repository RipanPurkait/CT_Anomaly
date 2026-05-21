# CT Scan Abnormal vs Normal Classification with GradCAM Explainability

This repository contains a PyTorch-based deep learning pipeline to classify CT scan images as **Abnormal** (Abn) or **Normal** (Nor) using an EfficientNet architecture, complete with GradCAM activation mapping for model interpretability.

---

## 1. Dataset & Preprocessing

The dataset contains CT scan images organized into two classes: `yes` (Abnormal) and `no` (Normal).

### Dataset Split
* **Total Images:** 3,000 images
* **Training Set (80%):** 2,400 images (1,200 Normal, 1,200 Abnormal)
* **Validation Set (20%):** 600 images (300 Normal, 300 Abnormal)

### Image Preprocessing & Augmentation
* **Image Size:** All images are resized to $224 \times 224$ pixels.
* **Normalization:** Normalized using ImageNet mean `[0.485, 0.456, 0.406]` and standard deviation `[0.229, 0.224, 0.225]`.
* **Training Augmentations:**
  * Random Horizontal Flip ($p=0.5$)
  * Random Rotation (up to $\pm 5^\circ$)
  * Random Affine translation (up to $\pm 5\%$)

---

## 2. Model Architecture

We selected **EfficientNet-B0** as the core backbone model. 

* **Why EfficientNet-B0?**
  * Extremely parameter-efficient and lightweight (ideal for medical imaging where dataset size can be small).
  * Uses MBConv (Mobile Inverted Bottleneck Convolution) blocks, which extract highly rich feature hierarchies while keeping training fast.
  * Pretrained weights (`IMAGENET1K_V1`) provide excellent feature extraction starting points.
* **Architecture Customization:**
  * The final classification head is modified from multi-class to binary output by replacing the linear layer:
    ```python
    model.classifier[1] = nn.Linear(1280, 1)
    ```
  * Outputs raw logit values which are passed to a sigmoid function during validation and inference to get the abnormal probability.

---

## 3. Training Strategy

* **Loss Function:** Binary Cross-Entropy with Logits (`BCEWithLogitsLoss`). A dynamic positive class weight (`pos_weight`) is computed from class ratios to handle potential minor class imbalances.
* **Optimizer:** `AdamW` (learning rate = $1 \times 10^{-4}$, weight decay = $1 \times 10^{-4}$).
* **Learning Rate Scheduler:** `ReduceLROnPlateau` monitoring validation AUC (reduces learning rate by a factor of 0.5 with patience of 2 epochs if AUC plateaus).
* **Early Stopping:** Monitored on validation AUC with a patience of 5 epochs. In the final run, training early-stopped at Epoch 11 as validation AUC reached a perfect $1.000$.

### Threshold Optimization
To maximize clinical utility, the decision threshold was optimized on validation probabilities to maximize the **F1-score** while enforcing a strict constraint of **$\ge 90\%$ Sensitivity (Recall)**. 
* **Optimized Threshold:** `0.100`

---

## 4. Evaluation & Performance

The optimized model achieved near-perfect evaluation metrics on the validation dataset:

| Metric | Value |
| :--- | :--- |
| **Optimized Decision Threshold** | `0.100` |
| **Accuracy** | `0.997` (99.7%) |
| **Precision** | `1.000` (100.0%) |
| **Sensitivity (Recall)** | `0.993` (99.3%) |
| **F1-Score** | `0.997` |
| **Validation ROC-AUC** | `1.000` (100.0%) |

### Confusion Matrix
```
[[300   0]   # True Normal (TN), False Abnormal (FP)
 [  2 298]]  # False Normal (FN), True Abnormal (TP)
```

---

## 5. Testing & Explainability Pipeline

The testing pipeline in `test.py` validates the model on a sample of **10 patients** (5 Normal, 5 Abnormal) and saves a visualization plot to `quick_predictions.png`.

### GradCAM (Gradient-weighted Class Activation Mapping)
To explain the model's predictions, GradCAM is applied to the final convolutional layer of EfficientNet-B0:
```python
gradcam = GradCAM(model, model.features[-1])
```
It computes the gradients of the score for the abnormal class with respect to the feature map activations of the last convolutional layer. This highlights the exact regions in the CT scan that the model focused on to make its classification decision.

### How to Run Test
Ensure the virtual environment is active and run:
```bash
python3 test.py
```

### Inference Output
The output displays predictions, true labels, confidence scores, and saves `quick_predictions.png` containing:
1. **Original CT Image:** Labeled with True vs Predicted and confidence.
2. **GradCAM Heatmap:** Spatial activation map showing model attention.
3. **Overlay Image:** Heatmap overlaid on the original CT scan for direct anatomical correlation.
