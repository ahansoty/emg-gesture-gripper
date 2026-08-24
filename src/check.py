"""Sanity-check the collected EMG dataset.

Prints per-gesture summary statistics of the mean absolute value (MAV)
feature to confirm the three gesture classes are separable before training.

Run from the repository root:
    python src/check.py
"""

import os

import pandas as pd

df = pd.read_csv(os.path.join('data', 'emg_data.csv'))
print(df.groupby('label')['mav'].describe())
