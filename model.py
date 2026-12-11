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

# Step 2 - ensemble_soft_targets
def ensemble_soft_targets(logits_list, T=1.0, kind="arithmetic"):
    """
    Generate soft targets by combining predictions from an ensemble
    of models using either the arithmetic or geometric mean.

    Args:
        logits_list (list[torch.Tensor]): List of logits tensors from K
            models. All tensors must have the same shape (batch, classes).
        T (float): Positive temperature used to soften the probabilities.
        kind (str): Aggregation method, either "arithmetic" or "geometric".

    Returns:
        torch.Tensor: Combined probability distribution of shape
            (batch, classes), with each row summing to 1.

    Raises:
        ValueError: If the ensemble is empty or an unsupported aggregation
            method is specified.
    """
    if not logits_list:
        raise ValueError("logits_list must contain at least one model.")

    if kind not in ("arithmetic", "geometric"):
        raise ValueError(
            "kind must be either 'arithmetic' or 'geometric'."
        )

    # Convert each model's logits into temperature-scaled probabilities.
    probabilities = torch.stack(
        [softmax_with_temperature(logits, T) for logits in logits_list],
        dim=0
    )

    if kind == "arithmetic":
        # Compute the element-wise arithmetic mean across all models.
        return probabilities.mean(dim=0)

    # Compute the mean log-probability for each class.
    mean_log_probs = torch.log(probabilities).mean(dim=0)

    # Normalize the geometric mean using softmax.
    # This is mathematically equivalent to exponentiating the mean
    # log-probabilities and dividing by their sum.
    return torch.softmax(mean_log_probs, dim=-1)

# Step 3 - soft_cross_entropy
def soft_cross_entropy(student_logits, soft_targets, T):
    """
    Compute cross-entropy between teacher soft targets and the
    student's temperature-scaled probability distribution.

    Args:
        student_logits (torch.Tensor): Student model logits of shape
            (batch, classes).
        soft_targets (torch.Tensor): Teacher probability distributions
            of the same shape as student_logits.
        T (float): Positive temperature parameter.

    Returns:
        torch.Tensor: Mean soft cross-entropy loss as a scalar tensor.
    """
    if T <= 0:
        raise ValueError("Temperature T must be a positive number.")

    # Compute the student's log probabilities using temperature scaling.
    log_probs = torch.log_softmax(student_logits / T, dim=-1)

    # Calculate cross-entropy for each sample in the batch.
    per_sample_loss = -torch.sum(soft_targets * log_probs, dim=-1)

    # Return the mean loss across the batch.
    return per_sample_loss.mean()

