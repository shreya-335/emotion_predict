import pandas as pd
import numpy as np
import joblib, os

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif, VarianceThreshold
from sklearn.metrics import classification_report, confusion_matrix

# ── Load ──────────────────────────────────────────────────────────
df = pd.read_csv('data/processed/features.csv')
X  = df.drop('label', axis=1).values.astype(np.float32)
y  = df['label'].values.astype(int)

LABEL_NAMES = {0: 'Engaged', 1: 'Confused', 2: 'Bored'}

print(f"Dataset shape : {X.shape}")
print("Class counts  :")
for c, n in zip(*np.unique(y, return_counts=True)):
    print(f"  {c} ({LABEL_NAMES[c]:<10}): {n}")

# ── Remove constant features (FIX) ─────────────────────────────────
vt = VarianceThreshold(threshold=0.0)
X  = vt.fit_transform(X)

# ── Split ─────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# ── Scale ─────────────────────────────────────────────────────────
scaler     = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# ── Feature selection ─────────────────────────────────────────────
selector     = SelectKBest(f_classif, k=min(50, X_train_sc.shape[1]))
X_train_sel  = selector.fit_transform(X_train_sc, y_train)
X_test_sel   = selector.transform(X_test_sc)

# ── Baseline (no LDA) ─────────────────────────────────────────────
print("\n=== WITHOUT LDA (baseline) ===")
rf_base = RandomForestClassifier(
    n_estimators=300, class_weight='balanced',
    random_state=42, n_jobs=-1
)
rf_base.fit(X_train_sc, y_train)
acc_base = rf_base.score(X_test_sc, y_test)
print(f"RandomForest (no LDA): {acc_base*100:.2f}%")

# ── LDA ───────────────────────────────────────────────────────────
lda = LinearDiscriminantAnalysis(n_components=2)
X_train_lda = lda.fit_transform(X_train_sel, y_train)
X_test_lda  = lda.transform(X_test_sel)

print(f"\nLDA: {X_train_sel.shape[1]} → {X_train_lda.shape[1]} dims")
print(f"Explained variance: {np.round(lda.explained_variance_ratio_*100,2)}")

# ── Classifiers ───────────────────────────────────────────────────
results = {}

# SVM variants
for C in [1, 5, 10]:
    svm = SVC(kernel='rbf', C=C, gamma='scale',
              class_weight='balanced', probability=True)
    svm.fit(X_train_lda, y_train)
    acc = svm.score(X_test_lda, y_test)
    results[f'SVM C={C}'] = (acc, svm)

# Random Forest (better for your data)
rf = RandomForestClassifier(
    n_estimators=400,
    max_depth=15,
    min_samples_leaf=2,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)
rf.fit(X_train_lda, y_train)
results['RandomForest'] = (rf.score(X_test_lda, y_test), rf)

# ── Results ───────────────────────────────────────────────────────
print("\n=== WITH LDA ===")
for name, (acc, _) in sorted(results.items(), key=lambda x: -x[1][0]):
    print(f"{name:<15}: {acc*100:.2f}%")

best_name, (best_acc, best_clf) = max(results.items(), key=lambda x: x[1][0])

print(f"\n✓ Best Model: {best_name}")
print(f"Accuracy: {best_acc*100:.2f}%")
print(f"Change vs baseline: {(best_acc-acc_base)*100:.2f}%")

# ── Evaluation ────────────────────────────────────────────────────
y_pred = best_clf.predict(X_test_lda)

print("\nClassification Report:")
print(classification_report(
    y_test, y_pred,
    target_names=[LABEL_NAMES[i] for i in range(3)]
))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# ── Proper CV (FIXED PIPELINE) ────────────────────────────────────
pipe = Pipeline([
    ('vt', VarianceThreshold(0.0)),
    ('sc', StandardScaler()),
    ('sel', SelectKBest(f_classif, k=min(50, X.shape[1]))),
    ('lda', LinearDiscriminantAnalysis(n_components=2)),
    ('clf', RandomForestClassifier(
        n_estimators=300,
        max_depth=15,
        min_samples_leaf=2,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    ))
])

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(pipe, X, y, cv=cv, scoring='accuracy')

print(f"\n5-Fold CV: {cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%")

# ── Save everything ───────────────────────────────────────────────
os.makedirs('models', exist_ok=True)

joblib.dump(vt,        'models/variance.pkl')
joblib.dump(scaler,    'models/scaler.pkl')
joblib.dump(selector,  'models/selector.pkl')
joblib.dump(lda,       'models/lda_model.pkl')
joblib.dump(best_clf,  'models/classifier.pkl')

joblib.dump({
    'baseline': acc_base * 100,
    'lda': best_acc * 100,
    'cv_mean': cv_scores.mean() * 100,
    'cv_std': cv_scores.std() * 100,
    'labels': LABEL_NAMES,
    'model': best_name
}, 'models/metrics.pkl')

print("\nModels saved ✓")