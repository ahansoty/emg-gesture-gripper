"""Real-time gesture-controlled gripper loop.

Reads raw EMG samples from the Arduino over serial, classifies each
sliding window with the trained model, and sends the corresponding
servo angle back to the Arduino to actuate the gripper.

Run from the repository root (after training):
    python src/control.py
"""

import os
import pickle
import time

import numpy as np
import serial

SERIAL_PORT = 'COM3'
BAUD_RATE = 115200
WINDOW_SIZE = 50
MODEL_DIR = 'models'

# Servo endpoints calibrated for this gripper assembly
OPEN_ANGLE = 130
CLOSE_ANGLE = 60
REST_ANGLE = 95

GESTURE_TO_ANGLE = {
    'rest': REST_ANGLE,
    'open': OPEN_ANGLE,
    'fist': CLOSE_ANGLE
}


def extract_features(window):
    window = np.array(window)
    mav = np.mean(np.abs(window))
    rms = np.sqrt(np.mean(window**2))
    zc = np.sum(np.diff(np.sign(window)) != 0)
    wl = np.sum(np.abs(np.diff(window)))
    ssc = np.sum(np.diff(np.sign(np.diff(window))) != 0)
    return [mav, rms, zc, wl, ssc]


with open(os.path.join(MODEL_DIR, 'emg_model.pkl'), 'rb') as f:
    model = pickle.load(f)
with open(os.path.join(MODEL_DIR, 'scaler.pkl'), 'rb') as f:
    scaler = pickle.load(f)

ser = serial.Serial(SERIAL_PORT, BAUD_RATE)
time.sleep(2)
print('Running!')

buffer = []
last_angle = REST_ANGLE

while True:
    try:
        line = ser.readline().decode().strip()
        value = int(line)
        buffer.append(value)
        if len(buffer) == WINDOW_SIZE:
            features = extract_features(buffer)
            features_scaled = scaler.transform([features])
            gesture = model.predict(features_scaled)[0]
            angle = GESTURE_TO_ANGLE[gesture]
            if angle != last_angle:
                ser.write(f'{angle}\n'.encode())
                last_angle = angle
                print(f'Gesture: {gesture} -> {angle} deg')
            # 50% window overlap for faster response
            buffer = buffer[25:]
    except ValueError:
        pass
