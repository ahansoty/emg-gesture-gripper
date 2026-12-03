"""Evaluate the EMG gesture classifier.

Reproduces the numbers reported in the README from data/emg_data.csv:
held-out test accuracy, per-gesture precision / recall / F1, the
confusion matrix and 5-fold cross-validated accuracy. Saves the
confusion matrix as media/confusion_matrix.png.

Run from the repository root:
    python src/evaluate.py
"""

import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA_CSV = os.path.join('data', 'emg_data.csv')
FIGURE = os.path.join('media', 'confusion_matrix.png')
LABELS = ['fist', 'open', 'rest']

df = pd.read_csv(DATA_CSV)
X = df[['mav', 'rms', 'zc', 'wl', 'ssc']].values
y = df['label']

# Same split and preprocessing as train.py
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
model = LinearDiscriminantAnalysis()
model.fit(scaler.fit_transform(X_train), y_train)
predictions = model.predict(scaler.transform(X_test))

print(f'Test accuracy: {accuracy_score(y_test, predictions) * 100:.2f}%')
print(classification_report(y_test, predictions, labels=LABELS, digits=4))

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(
    make_pipeline(StandardScaler(), LinearDiscriminantAnalysis()), X, y, cv=cv)
print(f'5-fold cross-validated accuracy: {scores.mean() * 100:.2f}% '
      f'+/- {scores.std() * 100:.2f}%')

cm = confusion_matrix(y_test, predictions, labels=LABELS)
print('Confusion matrix (rows = true, columns = predicted):')
print(cm)

# Confusion matrix figure: one hue, light to dark, with the count in every cell
INK, MUTED = '#191919', '#666666'
blues = LinearSegmentedColormap.from_list('blues', ['#f1f6fd', '#cce3fd', '#338ced', '#0e3d7e'])
share = cm / cm.sum(axis=1, keepdims=True)

fig, ax = plt.subplots(figsize=(5.2, 4.6), dpi=200)
ax.imshow(share, cmap=blues, vmin=0, vmax=1)
for i in range(len(LABELS)):
    for j in range(len(LABELS)):
        ax.text(j, i, f'{cm[i, j]}', ha='center', va='center', fontsize=15,
                color='#ffffff' if share[i, j] > 0.5 else INK)
ax.set_xticks(range(len(LABELS)), labels=LABELS, fontsize=11, color=INK)
ax.set_yticks(range(len(LABELS)), labels=LABELS, fontsize=11, color=INK)
ax.set_xlabel('Predicted gesture', fontsize=11, color=MUTED, labelpad=8)
ax.set_ylabel('True gesture', fontsize=11, color=MUTED, labelpad=8)
ax.set_title(f'Held-out test windows (n = {cm.sum()})', fontsize=12, color=INK, loc='left', pad=10)
ax.set_xticks([x - 0.5 for x in range(1, len(LABELS))], minor=True)
ax.set_yticks([x - 0.5 for x in range(1, len(LABELS))], minor=True)
ax.grid(which='minor', color='#ffffff', linewidth=2)
ax.tick_params(which='both', length=0)
for spine in ax.spines.values():
    spine.set_visible(False)
fig.tight_layout()
fig.savefig(FIGURE, facecolor='#ffffff')
print(f'Saved {FIGURE}')
