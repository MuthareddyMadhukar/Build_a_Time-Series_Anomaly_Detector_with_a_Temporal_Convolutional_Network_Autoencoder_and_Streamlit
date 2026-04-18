import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import json
import os

st.set_page_config(page_title="Anomaly Detector", layout="wide")

st.title("Time-Series Anomaly Detection with TCN Autoencoder")

@st.cache_data
def load_data():
    # We load the test_windows, but realistically we only need the aligned test_data
    # For alignment, let's load test_raw from scaled test if we saved it...
    # test.npy is the full scaled test sequence.
    test_data = np.load('data/processed/test.npy')
    
    # Load anomaly scores and anomalies
    scores_df = pd.read_csv('results/anomaly_scores.csv')
    
    # Load reconstructions. The length of scores and reconstructions matches the number of windows.
    # The first (window_size - 1) points of test_data are not in the scores/reconstructions array.
    # We need to offset them.
    window_size = 100
    if os.path.exists('submission.json'):
        with open('submission.json', 'r') as f:
            config = json.load(f)
            window_size = config.get('model_hyperparameters', {}).get('window_size', 100)
            
    reconstructions = np.load('results/reconstructions_test.npy')
    
    return test_data, scores_df, reconstructions, window_size

test_data, scores_df, reconstructions, window_size = load_data()
num_channels = test_data.shape[1]

# Sidebar
st.sidebar.header("Controls")
channels = [f"Channel {i}" for i in range(num_channels)]

# 1. Signal Explorer
st.header("1. Signal Explorer")
selected_channels = st.multiselect("Select Channels to Display", channels, default=[channels[0]])

if selected_channels:
    fig = go.Figure()
    for ch in selected_channels:
        idx = int(ch.split(" ")[1])
        fig.add_trace(go.Scatter(y=test_data[:, idx], mode='lines', name=ch))
    fig.update_layout(title="Original Scaled Signals", xaxis_title="Timestep", yaxis_title="Value")
    st.plotly_chart(fig, use_container_width=True)

# 2. Reconstruction Overlay
st.header("2. Reconstruction Overlay")
recon_channel = st.selectbox("Select Channel for Reconstruction Overlay", channels)
recon_idx = int(recon_channel.split(" ")[1])

# For plotting reconstructions vs original, we align them using timestamps.
# The `scores_df['timestamp']` maps directly to the test_data index.
recon_x = scores_df['timestamp'].values
orig_y = test_data[recon_x, recon_idx]
recon_y = reconstructions[:, recon_idx]

fig_recon = go.Figure()
fig_recon.add_trace(go.Scatter(x=recon_x, y=orig_y, mode='lines', name='Original', line=dict(color='blue')))
fig_recon.add_trace(go.Scatter(x=recon_x, y=recon_y, mode='lines', name='Reconstructed', line=dict(color='red')))
fig_recon.update_layout(title=f"Reconstruction Overlay ({recon_channel})", xaxis_title="Timestep", yaxis_title="Value")
st.plotly_chart(fig_recon, use_container_width=True)

# 3. Anomaly Score Timeline
st.header("3. Anomaly Score Timeline")
max_score = float(scores_df['smoothed_error'].max())
threshold = st.slider("Anomaly Threshold", min_value=0.0, max_value=max_score, value=max_score * 0.1, step=max_score/200.0)

fig_scores = go.Figure()
fig_scores.add_trace(go.Scatter(x=scores_df['timestamp'], y=scores_df['smoothed_error'], mode='lines', name='Smoothed Error', line=dict(color='orange')))
fig_scores.add_hline(y=threshold, line_dash="dash", line_color="red", annotation_text="Threshold")

# Highlight anomalies
anomalies = scores_df[scores_df['smoothed_error'] > threshold]
fig_scores.add_trace(go.Scatter(x=anomalies['timestamp'], y=anomalies['smoothed_error'], mode='markers', name='Anomalies', marker=dict(color='red', size=8)))
fig_scores.update_layout(title="Smoothed Anomaly Score Over Time", xaxis_title="Timestep", yaxis_title="MSE")
st.plotly_chart(fig_scores, use_container_width=True)

# 4. Channel Contribution
st.header("4. Channel Contribution")
if not anomalies.empty:
    anomaly_indices = list(anomalies.index)
    selected_anomaly = st.selectbox("Select an anomaly index to view contribution:", anomaly_indices)
    
    # Calculate channel contribution (squared error per channel for the selected window)
    err_per_channel = (test_data[scores_df.loc[selected_anomaly, 'timestamp'], :] - reconstructions[selected_anomaly, :]) ** 2
    
    fig_cont = go.Figure(data=[go.Bar(x=channels, y=err_per_channel)])
    fig_cont.update_layout(title=f"Error Contribution at Timestep {scores_df.loc[selected_anomaly, 'timestamp']}", yaxis_title="Squared Error")
    st.plotly_chart(fig_cont, use_container_width=True)
else:
    st.info("No anomalies detected at the current threshold.")

# 5. Reporting
st.header("5. Reporting")
if st.button("Generate Full Report"):
    report = {
        "signalData": test_data.tolist(),
        "reconstructionData": reconstructions.tolist(),
        "anomalyScores": scores_df.to_dict('records')
    }
    
    if not anomalies.empty:
        # Just pick the first anomaly for contribution report
        first_anomaly = anomalies.index[0]
        err_ch = (test_data[scores_df.loc[first_anomaly, 'timestamp'], :] - reconstructions[first_anomaly, :]) ** 2
        report["channelContributions"] = err_ch.tolist()
    else:
        report["channelContributions"] = []
        
    with open('results/streamlit_report.json', 'w') as f:
        json.dump(report, f)
        
    st.success("Report successfully generated at `results/streamlit_report.json`!")
