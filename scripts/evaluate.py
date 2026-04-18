import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import genpareto
from train import TCNAutoencoder  # Import the model architecture

def get_reconstruction_errors(model, data_windows, device):
    """
    Computes the reconstruction error for each window.
    We take the Mean Squared Error of the entire window for each step,
    or specifically the last timestep. Let's use the last timestep's MSE 
    to assign an error to the specific point in time (causal detection).
    """
    model.eval()
    errors = []
    reconstructions = []
    
    # data_windows is (num_samples, window_size, in_channels)
    # Convert to PyTorch format (batch, channels, length)
    X = np.transpose(data_windows, (0, 2, 1))
    X_tensor = torch.tensor(X, dtype=torch.float32)
    
    batch_size = 128
    with torch.no_grad():
        for i in range(0, len(X_tensor), batch_size):
            batch = X_tensor[i:i+batch_size].to(device)
            recon = model(batch)
            
            # Revert to (batch, length, channels) for easier indexing
            batch_np = batch.cpu().numpy().transpose(0, 2, 1)
            recon_np = recon.cpu().numpy().transpose(0, 2, 1)
            reconstructions.append(recon_np[:, -1, :])
            # We care about the reconstruction error of the last element in the window
            # to simulate real-time anomaly detection.
            # MSE across channels for the last timestep
            err = np.mean((batch_np[:, -1, :] - recon_np[:, -1, :]) ** 2, axis=1)
            errors.extend(err)
            
    return np.array(errors), np.vstack(reconstructions)

def fit_pot_threshold(train_errors, initial_quantile=0.98, target_prob=1e-4):
    """
    Fits a Generalized Pareto Distribution to the tail of training errors
    to find a robust POT threshold.
    """
    t = np.quantile(train_errors, initial_quantile)
    peaks = train_errors[train_errors > t] - t
    
    if len(peaks) == 0:
        return t # Fallback if no peaks
        
    shape, loc, scale = genpareto.fit(peaks, floc=0)
    
    # Calculate threshold for desired probability
    # Formula: z_q = t + (scale / shape) * (((target_prob * n / N_t) ** -shape) - 1)
    # where n = total samples, N_t = number of peaks
    n = len(train_errors)
    Nt = len(peaks)
    
    if shape != 0:
        threshold = t + (scale / shape) * ( ((target_prob * n / Nt) ** -shape) - 1 )
    else:
        # Limit as shape -> 0
        threshold = t - scale * np.log(target_prob * n / Nt)
        
    return threshold

def main():
    # Load settings
    with open('submission.json', 'r') as f:
        config = json.load(f)
        hp = config.get('model_hyperparameters', {})
        tcn_layers = hp.get('tcn_layers', 3)
        tcn_kernel_size = hp.get('tcn_kernel_size', 3)
        latent_dim = hp.get('latent_dim', 16)
        
        tp = config.get('thresholding_params', {})
        percentile_q = tp.get('percentile', {}).get('quantile', 0.99)
        pot_q = tp.get('pot', {}).get('initial_quantile', 0.98)

    print("Loading data...")
    train_windows = np.load('data/processed/train_windows.npy')
    test_windows = np.load('data/processed/test_windows.npy')
    in_channels = train_windows.shape[2]
    window_size = hp.get('window_size', 100)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = TCNAutoencoder(in_channels=in_channels, num_layers=tcn_layers, 
                           kernel_size=tcn_kernel_size, latent_dim=latent_dim)
    model.load_state_dict(torch.load('models/tcn_autoencoder.pth', map_location=device))
    model.to(device)

    print("Calculating reconstruction errors...")
    train_errors, _ = get_reconstruction_errors(model, train_windows, device)
    test_errors, test_reconstructed = get_reconstruction_errors(model, test_windows, device)

    print("Smoothing errors via EMA...")
    # Pad the beginning of test set with 0s for steps before the first window is full
    # Actually, the window index i corresponds to time i + window_size - 1
    # For alignment, we can just use the indices starting from window_size - 1.
    
    smoothed_train_errors = pd.Series(train_errors).ewm(span=10).mean().values
    smoothed_test_errors = pd.Series(test_errors).ewm(span=10).mean().values

    # Fit thresholds on TRAINING data
    threshold_percentile = np.quantile(smoothed_train_errors, percentile_q)
    threshold_pot = fit_pot_threshold(smoothed_train_errors, initial_quantile=pot_q, target_prob=0.001)
    
    print(f"Percentile ({percentile_q}) Threshold: {threshold_percentile:.5f}")
    print(f"POT Threshold: {threshold_pot:.5f}")

    # Detect anomalies on TEST data
    anomalies_perc_idx = np.where(smoothed_test_errors > threshold_percentile)[0]
    anomalies_pot_idx = np.where(smoothed_test_errors > threshold_pot)[0]

    os.makedirs('results', exist_ok=True)
    
    # We add (window_size - 1) to the index to map it to the original timeline
    timestamps = np.arange(len(smoothed_test_errors)) + (window_size - 1)

    scores_df = pd.DataFrame({
        'timestamp': timestamps,
        'raw_error': test_errors,
        'smoothed_error': smoothed_test_errors
    })
    scores_df.to_csv('results/anomaly_scores.csv', index=False)

    perc_df = pd.DataFrame({
        'timestamp': timestamps[anomalies_perc_idx],
        'anomaly_score': smoothed_test_errors[anomalies_perc_idx]
    })
    perc_df.to_csv('results/anomalies_percentile.csv', index=False)

    pot_df = pd.DataFrame({
        'timestamp': timestamps[anomalies_pot_idx],
        'anomaly_score': smoothed_test_errors[anomalies_pot_idx]
    })
    pot_df.to_csv('results/anomalies_pot.csv', index=False)

    np.save('results/reconstructions_test.npy', test_reconstructed)

    print(f"Detected {len(anomalies_perc_idx)} anomalies using Percentile.")
    print(f"Detected {len(anomalies_pot_idx)} anomalies using POT.")
    print("Evaluation complete. Results saved to results/")

if __name__ == '__main__':
    main()
