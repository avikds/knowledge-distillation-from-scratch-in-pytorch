"""
Knowledge Distillation from Scratch in PyTorch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - softmax_with_temperature
import torch

def softmax_with_temperature(logits, T=1.0):
    """
    Compute temperature-scaled softmax probabilities over the last dimension.

    Args:
        logits (torch.Tensor): Input tensor containing class scores.
        T (float): Positive temperature parameter. Higher temperatures
                   produce softer probability distributions.

    Returns:
        torch.Tensor: Probability tensor with the same shape as logits.
    """
    if T <= 0:
        raise ValueError("Temperature T must be a positive number.")

    # Scale the logits by the temperature.
    scaled_logits = logits / T

    # Apply numerically stable softmax over the last dimension.
    probabilities = torch.softmax(scaled_logits, dim=-1)

    return probabilities

