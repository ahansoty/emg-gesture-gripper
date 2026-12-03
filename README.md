# EMG Gesture-Controlled Robotic Gripper

A robotic gripper controlled by forearm muscle activity. Surface EMG signals are read with a MyoWare 2.0 muscle sensor, streamed through an Arduino Uno R3, and classified in real time into one of three hand gestures — **rest**, **open**, and **fist** — which drive the gripper's servo.

<p align="center">
  <img src="media/emg-assembly.jpg" alt="Assembled EMG gripper" width="600">
</p>

## Results

Trained on **9,000 labeled feature windows** (3,000 per gesture) collected with the sensor on the forearm flexor group. Model: Linear Discriminant Analysis on five standardized time-domain features, evaluated on a held-out 20% test set (1,800 windows).

| Metric | Value |
|---|---|
| Test accuracy | **99.39%** |
| 5-fold cross-validated accuracy | **99.49% ± 0.09%** |
| Macro F1-score | 0.9939 |

Per-gesture performance on the test set:

| Gesture | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| Fist | 1.0000 | 0.9913 | 0.9956 | 572 |
| Open | 0.9919 | 0.9903 | 0.9911 | 617 |
| Rest | 0.9903 | 1.0000 | 0.9951 | 611 |

Confusion matrix (rows = true, columns = predicted; order: fist, open, rest):

```
[[567   5   0]
 [  0 611   6]
 [  0   0 611]]
```

<p align="center">
  <img src="media/confusion_matrix.png" alt="Confusion matrix on the held-out test set" width="420">
</p>

Only 11 of 1,800 test windows were misclassified, all between adjacent activation levels (fist→open, open→rest) — never in a direction that would cause an unintended grip.

## How it works

```
MyoWare 2.0 ──> Arduino Uno R3 ──serial──> Python: sliding window ──> feature
 (forearm)        (ADC @ A0)      115200      (50 samples, 50%        extraction
                                              overlap)                    │
                                                                          ▼
Gripper servo <──serial── angle command <── gesture ──> LDA classifier <── StandardScaler
  (pin 9)                                  mapping
```

1. **Acquisition** — the Arduino reads the MyoWare 2.0 envelope output on `A0` and streams samples over serial at 115200 baud.
2. **Feature extraction** — Python buffers samples into 50-sample windows (50% overlap during control) and computes five standard time-domain EMG features:

   | Feature | Description |
   |---|---|
   | MAV | Mean absolute value — average signal amplitude |
   | RMS | Root mean square — signal power |
   | ZC | Zero crossings — frequency content |
   | WL | Waveform length — cumulative signal complexity |
   | SSC | Slope sign changes — frequency/complexity |

3. **Classification** — features are standardized and classified by a Linear Discriminant Analysis model into `rest`, `open`, or `fist`.
4. **Actuation** — each gesture maps to a calibrated servo angle (rest 95°, open 130°, fist 60°). The angle is sent back to the Arduino, which drives the gripper servo. Commands are only sent on gesture *changes*, so the servo isn't spammed while a gesture is held.

## Hardware

- **MyoWare 2.0** muscle sensor (surface EMG, envelope output) on the forearm flexors
- **Arduino Uno R3** — analog acquisition and servo control
- Hobby servo driving a 3D-printed/assembled gripper mechanism
- Wiring: MyoWare ENV → `A0`, servo signal → pin `9`

## Repository structure

```
├── arduino/
│   └── emg_gripper/
│       └── emg_gripper.ino    # Uno firmware: EMG streaming + servo commands
├── src/
│   ├── data_collection.py     # Guided collection of labeled feature windows
│   ├── check.py               # Dataset sanity check (per-gesture MAV stats)
│   ├── train.py               # Train LDA classifier, report accuracy, save model
│   ├── evaluate.py            # Reproduce the reported metrics and the confusion matrix figure
│   └── control.py             # Real-time gesture → gripper control loop
├── data/
│   └── emg_data.csv           # Collected dataset (9,000 labeled windows)
└── media/
    ├── emg-assembly.jpg       # Assembled gripper
    └── confusion_matrix.png   # Test-set confusion matrix (from src/evaluate.py)
```

## Getting started

```bash
pip install -r requirements.txt
```

1. **Flash the firmware** — upload `arduino/emg_gripper/emg_gripper.ino` to the Uno (Servo library, built in).
2. **Collect data** (or use the included dataset) — with the sensor placed on the forearm:
   ```bash
   python src/data_collection.py
   ```
3. **Inspect the dataset** — confirm the gesture classes are separable:
   ```bash
   python src/check.py
   ```
4. **Train the classifier** — prints test accuracy and the confusion matrix, saves the model and scaler to `models/`:
   ```bash
   python src/train.py
   ```
5. **Reproduce the reported metrics** — prints the test accuracy, per-gesture scores and 5-fold cross-validated accuracy, and saves the confusion matrix figure:
   ```bash
   python src/evaluate.py
   ```
6. **Run the gripper**:
   ```bash
   python src/control.py
   ```

> Set `SERIAL_PORT` in the Python scripts to match your Arduino's port (default `COM3`).

## Author

Aditya Hansoty
