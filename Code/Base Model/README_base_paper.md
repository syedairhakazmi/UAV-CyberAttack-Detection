# Base Paper Implementation — VTOL FL vs My TCN Model
## "Security Enhancement in AAV Swarms: A Case Study Using Federated Learning and SHAP Analysis"

---

## 1. What this script does

Implements **exactly** the base paper's method:
- **Algorithm 1**: Merge CSV sensor logs per timestamp → interpolate NaN → drop inf/NaN columns
- **Algorithm 2**: FedAvg weight averaging across virtual clients
- **Neural Network**: 2 hidden layers + BatchNorm + ReLU → Sigmoid output (binary BCE loss)
- **Optimizer**: SGD (lr=0.01, momentum=0.9, weight_decay=1e-4)
- **Training**: 5 communication rounds, 10 local epochs/round, patience=4 early stopping
- **Evaluation**: Stratified k-fold (5 folds), saving per-round metrics

Scope: **VTOL data only** (Normal + GPS Spoofing, binary classification)

Expected result: ~68% accuracy on VTOL (matching Table 3 in paper)

---

## 2. Setup

### Install dependencies
```bash
pip install numpy pandas scikit-learn torch matplotlib
```

### Edit DATA_ROOT in the script
```python
DATA_ROOT = r"C:\path\to\UAVAttackData\Simulated - OTU Survey\PX4-VTOL-SITL"
```
This folder must contain subfolders: `Normal/` and `GPS Spoofing/`

---

## 3. Prepare YOUR saved results for comparison

Create a folder called `my_model_outputs/` (or change `MY_RESULTS_DIR` in the script).

Inside it, save **two CSV files** from your TCN training run:

### `my_model_outputs/my_metrics.csv`
One row, these exact column names:
```csv
accuracy,precision,recall,f1,val_loss
85.5,88.2,83.1,85.6,0.312
```
(replace with your actual numbers — accuracy in %, loss as float)

### `my_model_outputs/my_history.csv`
One row per epoch:
```csv
epoch,train_loss,val_loss,train_acc,val_acc
1,0.65,0.60,72.1,74.3
2,0.45,0.42,81.2,80.5
...
30,0.12,0.15,97.1,95.8
```
(train_acc and val_acc in %)

---

## 4. Run

```bash
python base_paper_vtol.py
```

---

## 5. Outputs generated (in `base_paper_outputs/`)

| File | Description |
|------|-------------|
| `base_paper_metrics.csv` | Final accuracy, precision, recall, F1, val_loss |
| `base_paper_history.csv` | Per-round metrics for the best fold |
| `base_paper_avg_history.csv` | Averaged across all folds |
| `base_paper_predictions.csv` | y_true vs y_pred for best fold |
| `base_paper_confusion_matrix.csv` | Confusion matrix |
| `base_paper_classification_report.txt` | Sklearn classification report |
| `comparison_loss_curves.png` | Loss: base paper vs your model |
| `comparison_accuracy_curves.png` | Accuracy: base paper vs your model |
| `comparison_metrics_bar.png` | Final metrics bar chart |
| `comparison_convergence_overlay.png` | Overlaid val curves (if your history loaded) |
| `comparison_table.csv` | Side-by-side metric table |

---

## 6. Key paper hyperparameters reproduced

| Parameter | Paper Value | Script Value |
|-----------|-------------|--------------|
| Optimizer | SGD | SGD |
| Learning rate | 0.01 | 0.01 |
| Momentum | 0.9 | 0.9 |
| Weight decay | 1e-4 | 1e-4 |
| Loss | Binary Cross-Entropy | BCELoss |
| Batch size | 512 | 512 |
| Local epochs | 10 | 10 |
| Comm rounds | 5 | 5 |
| Early stopping patience | 4 | 4 |
| Hidden layers | 2 (ReLU + BatchNorm) | 2 (ReLU + BatchNorm) |
| Output activation | Sigmoid | Sigmoid |
| Validation | Stratified k-fold | Stratified 5-fold |
| Aggregation | FedAvg (weight mean) | FedAvg (weight mean) |

---

## 7. Why ~68% on VTOL?

The paper reports this in Table 3. VTOL shows lower performance than Plane/Quad
because VTOL flight dynamics differ significantly between Normal and GPS Spoofing
conditions, leading to class confusion. The base FedAvg NN has no temporal
modelling — your TCN with attention is designed to address exactly this.
