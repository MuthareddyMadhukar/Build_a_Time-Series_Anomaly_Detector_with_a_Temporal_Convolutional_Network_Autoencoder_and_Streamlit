import numpy as np
import os
import pickle
from sklearn.preprocessing import MinMaxScaler
import json

def generate_synthetic_data(num_train=5000, num_test=3000, num_channels=3):
    """Generates synthetic multivariate time-series data with injected anomalies."""
    np.random.seed(42)
    
    def generate_base_signal(n, c):
        x = np.linspace(0, 50 * np.pi, n)
        if c == 0:
            return np.sin(x) + np.random.normal(0, 0.1, n)
        elif c == 1:
            return np.cos(x * 0.5) + np.cumsum(np.random.normal(0, 0.05, n))
        elif c == 2:
            return np.sin(x * 2) + np.cos(x) + np.random.normal(0, 0.2, n)
        return np.random.normal(0, 1, n)

    train_data = np.zeros((num_train, num_channels))
    test_data = np.zeros((num_test, num_channels))

    for c in range(num_channels):
        train_data[:, c] = generate_base_signal(num_train, c)
        test_data[:, c] = generate_base_signal(num_test, c)
    
    # Inject anomalies into test data
    # 1. Point anomaly: Sudden spike in Channel 0
    test_data[1000:1010, 0] += 5.0
    
    # 2. Contextual anomaly: Sudden variance increase in Channel 1
    test_data[2000:2100, 1] += np.random.normal(0, 2.0, 100)
    
    # 3. Collective anomaly: Signal drops to flatline in Channel 2
    test_data[500:550, 2] = 0.0
    
    return train_data, test_data

def create_windows(data, window_size):
    """Creates overlapping windows from the time-series data."""
    windows = []
    for i in range(len(data) - window_size + 1):
        windows.append(data[i:i + window_size])
    return np.array(windows)

def main():
    # Load settings from submission.json if present
    window_size = 100
    if os.path.exists('submission.json'):
        with open('submission.json', 'r') as f:
            config = json.load(f)
            window_size = config.get('model_hyperparameters', {}).get('window_size', 100)

    print(f"Generating synthetic data with window size {window_size}...")
    train_data, test_data = generate_synthetic_data()

    print("Scaling data...")
    scaler = MinMaxScaler()
    train_scaled = scaler.fit_transform(train_data)
    test_scaled = scaler.transform(test_data)

    print("Creating windows...")
    train_windows = create_windows(train_scaled, window_size)
    test_windows = create_windows(test_scaled, window_size)

    # Save artifacts
    os.makedirs('data/processed', exist_ok=True)
    os.makedirs('models', exist_ok=True)

    np.save('data/processed/train.npy', train_scaled)
    np.save('data/processed/test.npy', test_scaled)
    np.save('data/processed/train_windows.npy', train_windows)
    np.save('data/processed/test_windows.npy', test_windows)

    with open('models/scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)

    print(f"Train windows shape: {train_windows.shape}")
    print(f"Test windows shape: {test_windows.shape}")
    print("Data preprocessing complete.")

if __name__ == '__main__':
    main()
