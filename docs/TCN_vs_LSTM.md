# Architectural Justification: TCN vs. LSTM for Time-Series Anomaly Detection

When tackling sequence modeling tasks, Recurrent Neural Networks (RNNs) and their variants, Long Short-Term Memory (LSTM) and Gated Recurrent Units (GRU), have historically been the default choices. However, for this anomaly detection project, we selected a Temporal Convolutional Network (TCN). Below is a detailed justification detailing why TCNs offer significant advantages over LSTMs for modeling multivariate sensor data.

## 1. Parallelization and Training Speed
**LSTMs** inherently rely on sequential processing. To compute the hidden state at timestep $t$, the network must first compute and wait for the hidden state from timestep $t-1$. This sequential dependency fundamentally prevents parallelization along the temporal dimension during training, making LSTMs notoriously slow to train, especially on long sequences.

**TCNs**, by contrast, consist of 1D convolutional layers. A convolution can be computed across the entire sequence simultaneously because the filter simply slides across the data. There is no hidden state passed from step to step that must be computed sequentially.
*In this project*, training our TCN across 20 epochs took mere seconds on a standard CPU batching 100-step windows, whereas an LSTM of equivalent representational power would be significantly bottle-necked.

## 2. Gradient Flow (Vanishing/Exploding Gradients)
**LSTMs** pass a hidden state through the entire sequence. As the sequence length increases, the gradients computed during backpropagation must travel backwards through many timesteps. Even with gating mechanisms, LSTMs struggle with vanishing or exploding gradients over exceptionally long sequences.

**TCNs** utilize residual connections identically to ResNets in computer vision. A residual block adds the input of the block directly to the output. This provides a direct path for the gradient back to earlier layers without passing through non-linear activation functions, completely mitigating the vanishing gradient problem and allowing for the stable training of very deep networks.

## 3. Receptive Field Management
**LSTMs** have a theoretical infinite "memory" or receptive field, but in reality, their ability to retain information degrades quickly. Controlling exactly what they remember and forget is opaque and managed entirely by the learned gates.

**TCNs** offer precise control over the receptive field size. Using **dilated convolutions** (where the convolutional filter skips inputs with a defined step size), a stacked TCN can exponentially increase its receptive field without substantially increasing the number of parameters. 
If a user knows their seasonality is exactly 1000 timesteps, they can construct a TCN with a guaranteed receptive field of >1000 simply by calculating $ \text{Receptive Field} = 1 + 2 \cdot (kernel - 1) \cdot \sum \text{dilations} $. This predictability is invaluable for engineering robust time-series forecasting and anomaly scoring.

## Conclusion
Given their massive speedups from parallelization, highly stable gradient paths via residual connections, and precise control over the memory window via dilated convolutions, TCNs are not only faster to train but often more predictable and robust in production than their recurrent counterparts.
