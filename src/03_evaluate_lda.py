"""
Generate all evaluation plots — saves to outputs/ without needing a display.
"""

import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import joblib, os
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix

os.makedirs('outputs', exist_ok=True)

# ── Load data ─────────────────────────────────────────────────────
df = pd.read_csv('data/processed/features.csv')
X  = df.drop('label', axis=1).values.astype(np.float32)
y  = df['label'].values.astype(int)

LABEL_NAMES = {0: 'Engaged', 1: 'Confused', 2: 'Bored'}
COLORS      = {0: '#2ecc71', 1: '#e67e22', 2: '#3498db'}
label_list  = [LABEL_NAMES[i] for i in sorted(LABEL_NAMES)]

# ── Load pipeline ─────────────────────────────────────────────────
vt        = joblib.load('models/variance.pkl')
scaler    = joblib.load('models/scaler.pkl')
selector  = joblib.load('models/selector.pkl')
lda_model = joblib.load('models/lda_model.pkl')
clf       = joblib.load('models/classifier.pkl')

# ── Apply pipeline ────────────────────────────────────────────────
X_vt   = vt.transform(X)
X_sc   = scaler.transform(X_vt)
X_sel  = selector.transform(X_sc)
X_lda  = lda_model.transform(X_sel)

print("X_sc shape:", X_sc.shape)
print("X_lda shape:", X_lda.shape)

# ── Plot 1: PCA vs LDA ───────────────────────────────────────────
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_sc)

# If LDA is 1D → convert to 2D
if X_lda.shape[1] == 1:
    X_lda_plot = np.hstack([X_lda, np.zeros((X_lda.shape[0], 1))])
else:
    X_lda_plot = X_lda

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

for ax, X_plot, title in [
    (axes[0], X_pca, 'Before LDA (PCA)'),
    (axes[1], X_lda_plot, 'After LDA'),
]:
    for label in sorted(LABEL_NAMES):
        mask = y == label
        idx = np.where(mask)[0]

        # limit points for speed
        if len(idx) > 2000:
            idx = np.random.choice(idx, 2000, replace=False)

        ax.scatter(
            X_plot[idx, 0],
            X_plot[idx, 1],
            c=COLORS[label],
            label=LABEL_NAMES[label],
            alpha=0.4,
            s=12
        )

    ax.set_title(title)
    ax.legend()

plt.tight_layout()
plt.savefig('outputs/lda_comparison.png')
plt.close()
print("Saved → outputs/lda_comparison.png")

# ── Plot 2: Variance ─────────────────────────────────────────────
fig, ax = plt.subplots()

if hasattr(lda_model, "explained_variance_ratio_"):
    evr = lda_model.explained_variance_ratio_ * 100
    labels = [f'LD{i+1}' for i in range(len(evr))]
    ax.bar(labels, evr)
else:
    ax.text(0.5, 0.5, "No variance info", ha='center')

plt.savefig('outputs/lda_variance.png')
plt.close()
print("Saved → outputs/lda_variance.png")

# ── Plot 3: Accuracy ─────────────────────────────────────────────
fig, ax = plt.subplots()

try:
    metrics = joblib.load('models/metrics.pkl')
    baseline = metrics.get('baseline', 0)
    lda_acc  = metrics.get('lda', 0)

    ax.bar(['Without LDA','With LDA'], [baseline, lda_acc])
except:
    ax.text(0.5, 0.5, "metrics.pkl missing keys", ha='center')

plt.savefig('outputs/accuracy_comparison.png')
plt.close()
print("Saved → outputs/accuracy_comparison.png")

# ── Plot 4: Confusion Matrix ─────────────────────────────────────
y_pred = clf.predict(X_lda)
cm = confusion_matrix(y, y_pred)

fig, ax = plt.subplots()
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    xticklabels=label_list,
    yticklabels=label_list,
    cmap='Blues'
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig('outputs/confusion_matrix.png')
plt.close()

print("Saved → outputs/confusion_matrix.png")

print("\n✓ All plots saved successfully!")