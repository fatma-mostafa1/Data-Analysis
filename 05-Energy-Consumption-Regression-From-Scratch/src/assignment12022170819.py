import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')          # save plots to files (no GUI required)
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "assignment1dataset.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

# ============================================================
# Load and prepare data
# ============================================================
df = pd.read_csv(DATA_PATH)

X_sf   = df['Square Footage'].values.astype(float)
X_occ  = df['Number of Occupants'].values.astype(float)
X_app  = df['Appliances Used'].values.astype(float)
X_temp = df['Average Temperature'].values.astype(float)
Y      = df['Energy Consumption'].values.astype(float)

# Normalise a 1-D array to [0, 1]
def normalize(arr):
    mn, mx = arr.min(), arr.max()
    return (arr - mn) / (mx - mn)

# Normalise a 2-D feature matrix column-wise
def normalize_matrix(X):
    mn  = X.min(axis=0)
    mx  = X.max(axis=0)
    return (X - mn) / (mx - mn)

# ============================================================
# Simple Linear Regression – gradient descent from scratch
# ============================================================
def simple_linear_regression(X_raw, Y, lr, epochs):
    X = normalize(X_raw)
    n = len(X)
    m, c = 0.0, 0.0            # weights initialised to zero
    for _ in range(epochs):
        Y_pred = m * X + c
        err    = Y_pred - Y
        m -= lr * (2 / n) * np.dot(err, X)
        c -= lr * (2 / n) * np.sum(err)
    Y_pred = m * X + c
    mse = np.mean((Y_pred - Y) ** 2)
    return m, c, mse

# ============================================================
# Multiple Linear Regression – gradient descent from scratch
# ============================================================
def multiple_linear_regression(X_raw_matrix, Y, lr, epochs):
    X = normalize_matrix(X_raw_matrix)
    n, k = X.shape
    weights = np.zeros(k)      # weights initialised to zero
    bias    = 0.0
    for _ in range(epochs):
        Y_pred  = X @ weights + bias
        err     = Y_pred - Y
        weights -= lr * (2 / n) * (X.T @ err)
        bias    -= lr * (2 / n) * np.sum(err)
    Y_pred = X @ weights + bias
    mse = np.mean((Y_pred - Y) ** 2)
    return weights, bias, mse

# ============================================================
# Hyperparameter grids
# ============================================================
lr_values    = [1e-4, 5e-4, 1e-3, 5e-3, 1e-2]
epoch_values = [100, 500, 1000, 2000, 5000]

BEST_LR     = 1e-3
BEST_EPOCHS = 2000

# ============================================================
# Helper: scan lr / epochs for one model
# ============================================================
def scan_lr(model_fn, *args):
    return [model_fn(*args, lr=lr, epochs=BEST_EPOCHS)[-1] for lr in lr_values]

def scan_epochs(model_fn, *args):
    return [model_fn(*args, lr=BEST_LR, epochs=ep)[-1] for ep in epoch_values]

# Wrappers that accept lr/epochs as kwargs
def slr(X_raw, lr, epochs):
    return simple_linear_regression(X_raw, Y, lr, epochs)

def mlr(X_raw_matrix, lr, epochs):
    return multiple_linear_regression(X_raw_matrix, Y, lr, epochs)

# ============================================================
# === SIMPLE LINEAR REGRESSION TRIALS ===
# Trial 1 – Square Footage
# Trial 2 – Number of Occupants
# Trial 3 – Appliances Used
# Trial 4 – Average Temperature
# Trial 5 – Calculated: Appliances Used * Number of Occupants
# ============================================================

print("=" * 60)
print("SIMPLE LINEAR REGRESSION")
print("=" * 60)

# --- Trial 1: Square Footage ---
m1, c1, mse1 = simple_linear_regression(X_sf, Y, BEST_LR, BEST_EPOCHS)
print(f"\nTrial 1 | X = Square Footage")
print(f"  m={m1:.4f}  c={c1:.4f}  MSE={mse1:.2f}")

lr_mse_slr1 = [slr(X_sf, lr=lr, epochs=BEST_EPOCHS)[-1] for lr in lr_values]
ep_mse_slr1 = [slr(X_sf, lr=BEST_LR, epochs=ep)[-1]    for ep in epoch_values]

# --- Trial 2: Number of Occupants ---
m2, c2, mse2 = simple_linear_regression(X_occ, Y, BEST_LR, BEST_EPOCHS)
print(f"\nTrial 2 | X = Number of Occupants")
print(f"  m={m2:.4f}  c={c2:.4f}  MSE={mse2:.2f}")

lr_mse_slr2 = [slr(X_occ, lr=lr, epochs=BEST_EPOCHS)[-1] for lr in lr_values]
ep_mse_slr2 = [slr(X_occ, lr=BEST_LR, epochs=ep)[-1]    for ep in epoch_values]

# --- Trial 3: Appliances Used ---
m3, c3, mse3 = simple_linear_regression(X_app, Y, BEST_LR, BEST_EPOCHS)
print(f"\nTrial 3 | X = Appliances Used")
print(f"  m={m3:.4f}  c={c3:.4f}  MSE={mse3:.2f}")

lr_mse_slr3 = [slr(X_app, lr=lr, epochs=BEST_EPOCHS)[-1] for lr in lr_values]
ep_mse_slr3 = [slr(X_app, lr=BEST_LR, epochs=ep)[-1]    for ep in epoch_values]

# --- Trial 4: Average Temperature ---
m4, c4, mse4 = simple_linear_regression(X_temp, Y, BEST_LR, BEST_EPOCHS)
print(f"\nTrial 4 | X = Average Temperature")
print(f"  m={m4:.4f}  c={c4:.4f}  MSE={mse4:.2f}")

lr_mse_slr4 = [slr(X_temp, lr=lr, epochs=BEST_EPOCHS)[-1] for lr in lr_values]
ep_mse_slr4 = [slr(X_temp, lr=BEST_LR, epochs=ep)[-1]    for ep in epoch_values]

# --- Trial 5: Appliances Used * Number of Occupants (calculated feature) ---
X_calc = X_app * X_occ
m5, c5, mse5 = simple_linear_regression(X_calc, Y, BEST_LR, BEST_EPOCHS)
print(f"\nTrial 5 | X = Appliances Used * Number of Occupants (calculated)")
print(f"  m={m5:.4f}  c={c5:.4f}  MSE={mse5:.2f}")

lr_mse_slr5 = [slr(X_calc, lr=lr, epochs=BEST_EPOCHS)[-1] for lr in lr_values]
ep_mse_slr5 = [slr(X_calc, lr=BEST_LR, epochs=ep)[-1]    for ep in epoch_values]

# ============================================================
# === MULTIPLE LINEAR REGRESSION TRIALS ===
# Trial 6 – Square Footage + Number of Occupants
# Trial 7 – All four features
# ============================================================

print("\n" + "=" * 60)
print("MULTIPLE LINEAR REGRESSION")
print("=" * 60)

# --- Trial 6: Square Footage + Number of Occupants ---
X_mlr1 = np.column_stack([X_sf, X_occ])
w6, b6, mse6 = multiple_linear_regression(X_mlr1, Y, BEST_LR, BEST_EPOCHS)
print(f"\nTrial 6 | Features = Square Footage + Number of Occupants")
print(f"  weights={w6}  bias={b6:.4f}  MSE={mse6:.2f}")

lr_mse_mlr1 = [mlr(X_mlr1, lr=lr, epochs=BEST_EPOCHS)[-1] for lr in lr_values]
ep_mse_mlr1 = [mlr(X_mlr1, lr=BEST_LR, epochs=ep)[-1]    for ep in epoch_values]

# --- Trial 7: All four features ---
X_mlr2 = np.column_stack([X_sf, X_occ, X_app, X_temp])
w7, b7, mse7 = multiple_linear_regression(X_mlr2, Y, BEST_LR, BEST_EPOCHS)
print(f"\nTrial 7 | Features = All four columns")
print(f"  weights={w7}  bias={b7:.4f}  MSE={mse7:.2f}")

lr_mse_mlr2 = [mlr(X_mlr2, lr=lr, epochs=BEST_EPOCHS)[-1] for lr in lr_values]
ep_mse_mlr2 = [mlr(X_mlr2, lr=BEST_LR, epochs=ep)[-1]    for ep in epoch_values]

# ============================================================
# Summary table
# ============================================================
print("\n" + "=" * 60)
print("MSE SUMMARY TABLE")
print("=" * 60)
print(f"{'Model':<45} {'MSE':>12}")
print("-" * 60)
print(f"{'Trial 1 – Square Footage':<45} {mse1:>12.2f}")
print(f"{'Trial 2 – Number of Occupants':<45} {mse2:>12.2f}")
print(f"{'Trial 3 – Appliances Used':<45} {mse3:>12.2f}")
print(f"{'Trial 4 – Average Temperature':<45} {mse4:>12.2f}")
print(f"{'Trial 5 – Appliances*Occupants (calc.)':<45} {mse5:>12.2f}")
print(f"{'Trial 6 – MLR: Sq.Footage + Occupants':<45} {mse6:>12.2f}")
print(f"{'Trial 7 – MLR: All four features':<45} {mse7:>12.2f}")

# ============================================================
# PLOT 1 – MSE vs Learning Rate (one figure, 7 subplots)
# ============================================================
lr_mse_all = [lr_mse_slr1, lr_mse_slr2, lr_mse_slr3,
              lr_mse_slr4, lr_mse_slr5, lr_mse_mlr1, lr_mse_mlr2]

labels = [
    "T1: Square Footage",
    "T2: Num. Occupants",
    "T3: Appliances Used",
    "T4: Avg. Temperature",
    "T5: App*Occ (calc.)",
    "T6: MLR (SF+Occ)",
    "T7: MLR (All 4)",
]

fig1, axes1 = plt.subplots(2, 4, figsize=(18, 8))
fig1.suptitle("MSE vs Learning Rate – All Models", fontsize=14, fontweight='bold')
axes1 = axes1.flatten()

for i, (mses, label) in enumerate(zip(lr_mse_all, labels)):
    axes1[i].plot(lr_values, mses, marker='o', color='steelblue')
    axes1[i].set_title(label, fontsize=9)
    axes1[i].set_xlabel("Learning Rate")
    axes1[i].set_ylabel("MSE")
    axes1[i].set_xscale('log')
    axes1[i].grid(True, alpha=0.4)

axes1[-1].set_visible(False)   # hide the empty 8th subplot
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "lr_vs_mse.png", dpi=150)
plt.show()

# ============================================================
# PLOT 2 – MSE vs Epochs (one figure, 7 subplots)
# ============================================================
ep_mse_all = [ep_mse_slr1, ep_mse_slr2, ep_mse_slr3,
              ep_mse_slr4, ep_mse_slr5, ep_mse_mlr1, ep_mse_mlr2]

fig2, axes2 = plt.subplots(2, 4, figsize=(18, 8))
fig2.suptitle("MSE vs Number of Epochs – All Models", fontsize=14, fontweight='bold')
axes2 = axes2.flatten()

for i, (mses, label) in enumerate(zip(ep_mse_all, labels)):
    axes2[i].plot(epoch_values, mses, marker='s', color='darkorange')
    axes2[i].set_title(label, fontsize=9)
    axes2[i].set_xlabel("Epochs")
    axes2[i].set_ylabel("MSE")
    axes2[i].grid(True, alpha=0.4)

axes2[-1].set_visible(False)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "epochs_vs_mse.png", dpi=150)
plt.show()
