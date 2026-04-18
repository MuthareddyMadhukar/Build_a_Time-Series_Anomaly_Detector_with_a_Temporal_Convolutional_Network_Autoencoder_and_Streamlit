# Time-Series Anomaly Detector

This is a complete, containerized unsupervised time-series anomaly detection pipeline utilizing a **Temporal Convolutional Network (TCN) Autoencoder** implemented in PyTorch. 

It handles synthetic multivariate sensor data generation, trains a deep learning model to reconstruct the signals, applies Peak-Over-Threshold (POT) and Percentile thresholding to robustly identify anomalies, and serves the results via an interactive Streamlit application.

## Prerequisites
- Docker
- Docker Compose

## Quickstart

1. **Deploy the full system**:
   ```bash
   docker-compose up --build
   ```
2. Navigate to `http://localhost:8501` to view the interactive dashboard.

## Manual Execution

If you prefer to run the scripts manually outside of Docker:
1. `python -m pip install -r requirements.txt`
2. `python scripts/preprocess_data.py` (Generates synthetic dataset and scaling)
3. `python scripts/train.py` (Trains the PyTorch TCN autoencoder)
4. `python scripts/evaluate.py` (Generates reconstruction errors and detects anomalies)
5. `streamlit run app/main.py` (Launches the dashboard)

## Project Structure
- `scripts/`: Python scripts for data manipulation, training, and inference.
- `app/`: Streamlit dashboard codebase.
- `docs/TCN_vs_LSTM.md`: Detailed discussion on the rationale behind choosing TCN over LSTM.
- `results/`: Output artifacts (CSVs, Reconstructions, Json reports).
- `models/`: Saved model parameter weights & scalers.
