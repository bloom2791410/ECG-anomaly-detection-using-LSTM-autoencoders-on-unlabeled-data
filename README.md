# ECG Anomaly Detection using Conv1D Autoencoder

## Overview

This project focuses on detecting abnormal ECG heartbeat patterns using a **1D Convolutional Autoencoder (Conv1D Autoencoder)**.

The model learns to reconstruct ECG heartbeat segments from unlabeled data. Reconstruction errors are then used to identify potentially abnormal patterns.

The project focuses on heartbeat-level anomaly detection rather than disease classification.

## Objectives

- Process raw ECG signals.
- Extract heartbeat segments based on R-peaks.
- Build a Conv1D Autoencoder for ECG reconstruction.
- Calculate reconstruction errors.
- Identify potentially abnormal heartbeat patterns using a statistical threshold.

## Methodology

The project pipeline consists of the following steps:

1. **Signal preprocessing:** Apply Butterworth bandpass filtering.
2. **Heartbeat segmentation:** Extract 150-sample segments around each R-peak (200 ms before and 400 ms after).
3. **Normalization:** Apply Z-score normalization.
4. **Model development:** Train a 1D Convolutional Autoencoder.
5. **Anomaly detection:** Calculate reconstruction errors and determine a threshold using the training error distribution.

## Model Architecture

The Conv1D Autoencoder consists of:

- Encoder: Conv1D and MaxPooling1D layers.
- Decoder: Conv1D and UpSampling1D layers.
- Reconstruction output: ECG heartbeat segment.

**Input shape:** (150, 1)

## Experimental Results

The final experiment reported:

| Metric | Result |
|---|---:|
| Best validation loss | 0.00021693 |
| Best epoch | 33 |
| Anomaly threshold | 0.000883 |
| Test heartbeat segments | 79,413 |
| Detected potential anomalies | 764 |
| Anomaly rate | 0.9621% |

These results represent reconstruction-based anomaly detection, not clinically confirmed abnormal heartbeats.

## Technologies

- Python
- TensorFlow / Keras
- NumPy
- SciPy
- Pandas
- Matplotlib
- NeuroKit2
- Jupyter Notebook

## Project Structure

```text
ECG-Anomaly-Detection/
├── data/
├── notebooks/
│   ├── README.md
│   └── 01_signal_preprocessing.ipynb
├── src/
│   ├── model.py
│   ├── preprocessing.py
│   └── evaluation.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Limitations

- The model has not been validated on an independent external dataset.
- The detected anomalies have not been clinically confirmed.
- Real-time deployment on embedded hardware has not yet been implemented.

## Future Work

- Improve model robustness.
- Evaluate the model on independent ECG datasets.
- Explore real-time ECG anomaly detection on embedded devices.

## Author

**Nguyễn Thị Ngọc Hân**

Mathematics and Informatics Student

VNU University of Science
