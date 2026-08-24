"""Train the EMG gesture classifier.

Fits a Linear Discriminant Analysis model on the five time-domain
features (MAV, RMS, ZC, WL, SSC), reports held-out test accuracy and
the confusion matrix, and saves the fitted model and feature scaler
to models/ for use by the real-time controller.

Run from the repository root:
    python src/train.py
"""

import os
import pickle

import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATA_CSV = os.path.join('data', 'emg_data.csv')
MODEL_DIR = 'models'

df = pd.read_csv(DATA_CSV)
X = df[['mav', 'rms', 'zc', 'wl', 'ssc']].values
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = LinearDiscriminantAnalysis()
model.fit(X_train, y_train)

predictions = model.predict(X_test)
print(f'Accuracy: {accuracy_score(y_test, predictions) * 100:.2f}%')
print('Confusion Matrix:')
print(confusion_matrix(y_test, predictions))

os.makedirs(MODEL_DIR, exist_ok=True)
with open(os.path.join(MODEL_DIR, 'emg_model.pkl'), 'wb') as f:
    pickle.dump(model, f)
with open(os.path.join(MODEL_DIR, 'scaler.pkl'), 'wb') as f:
    pickle.dump(scaler, f)

print('Model and scaler saved.')
