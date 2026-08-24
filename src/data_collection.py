"""Collect labeled EMG feature windows for gesture classification.

Streams raw EMG samples from the Arduino over serial, extracts
time-domain features over fixed-size windows, and writes each
labeled feature vector to data/emg_data.csv.

Run from the repository root:
    python src/data_collection.py
"""

import csv
import os
import time

import numpy as np
import serial

SERIAL_PORT = 'COM3'
BAUD_RATE = 115200
WINDOW_SIZE = 50
GESTURES = ['rest', 'open', 'fist']
OUTPUT_CSV = os.path.join('data', 'emg_data.csv')


def extract_features(window):
    window = np.array(window)
    mav = np.mean(np.abs(window))
    rms = np.sqrt(np.mean(window**2))
    zc = np.sum(np.diff(np.sign(window)) != 0)
    wl = np.sum(np.abs(np.diff(window)))
    ssc = np.sum(np.diff(np.sign(np.diff(window))) != 0)
    return [mav, rms, zc, wl, ssc]


ser = serial.Serial(SERIAL_PORT, BAUD_RATE)
time.sleep(2)

os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)

with open(OUTPUT_CSV, 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['mav', 'rms', 'zc', 'wl', 'ssc', 'label'])

    for gesture in GESTURES:
        print(f'\nGet ready: {gesture.upper()}')
        print('Starting in 3 seconds...')
        time.sleep(3)
        print('GO - hold steady!')

        buffer = []
        samples = 0
        target_samples = 60

        while samples < target_samples:
            try:
                line = ser.readline().decode().strip()
                value = int(line)
                buffer.append(value)
                if len(buffer) == WINDOW_SIZE:
                    features = extract_features(buffer)
                    writer.writerow(features + [gesture])
                    buffer = []
                    samples += 1
                    print(f'Sample {samples}/{target_samples}')
            except ValueError:
                pass

        print(f'{gesture} done!')

print(f'\nDone! {OUTPUT_CSV} saved.')
ser.close()
