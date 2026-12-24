# ECG-Anomaly-Detection-using-Conv1D-Autoencoder

## 1. Project Overview

This project focuses on detecting abnormal patterns in Electrocardiogram (ECG) signals using a Convolutional 1D Autoencoder.

The main objective is to identify heartbeat segments with unusual signal patterns through an unsupervised learning approach.

## 2. Objectives

- Process and analyze raw ECG signals.
- Segment ECG signals into individual heartbeats.
- Build a Conv1D Autoencoder to learn normal heartbeat patterns.
- Analyze reconstruction errors to identify potentially abnormal segments.

## 3. Technologies Used

- **Programming Language:** Python
- **Data Processing:** NumPy, Pandas
- **Visualization:** Matplotlib
- **Deep Learning:** Conv1D Autoencoder
- **Environment:** Jupyter Notebook

## 4. Methodology

### Data Preprocessing
- ECG signal filtering.
- Signal normalization.
- R-peak detection.
- Heartbeat segmentation.

### Model Architecture

The model uses a Convolutional 1D Autoencoder architecture:

- Encoder: Conv1D and MaxPooling1D layers.
- Latent representation: Compressed signal features.
- Decoder: Reconstructs the input heartbeat signal.

### Anomaly Detection

- Calculate reconstruction error using Mean Squared Error (MSE).
- Estimate a statistical threshold from training reconstruction errors.
- Identify heartbeat segments with reconstruction errors exceeding the threshold.

## 5. Model Evaluation

The model is trained and evaluated using training and validation data.

Model performance is analyzed through:
- Training and validation loss.
- Reconstruction error distribution.
- Statistical anomaly threshold.

## 6. Limitations

- The project focuses on heartbeat-level anomaly detection, not disease classification.
- An independent external test dataset has not yet been used.
- Real-time hardware deployment has not been implemented.

## 7. Future Work

- Evaluate the model on independent ECG datasets.
- Improve anomaly detection performance.
- Explore deployment on embedded systems for real-time ECG monitoring.

## 8. Author

**Nguyen Thi Ngoc Han**

Mathematics and Informatics Student  
VNU University of Science

GitHub: https://github.com/bloom2791410
