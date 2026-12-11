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

# Step 4 - distillation_loss
import torch.nn.functional as F


def distillation_loss(student_logits, soft_targets, labels, T, hard_weight=0.1):
    """
    Compute the combined knowledge distillation loss.

    The total loss consists of:
        1. Temperature-scaled soft-target cross-entropy, multiplied by T^2.
        2. Hard-label cross-entropy, weighted by hard_weight.

    Args:
        student_logits (torch.Tensor): Student model logits of shape
            (batch, classes).
        soft_targets (torch.Tensor): Teacher soft probability distributions
            of the same shape as student_logits.
        labels (torch.Tensor): Ground-truth class indices of shape (batch,).
        T (float): Positive temperature parameter.
        hard_weight (float): Weight assigned to the hard-label loss.
            Defaults to 0.1.

    Returns:
        torch.Tensor: Combined scalar distillation loss.
    """
    # Compute the soft-target cross-entropy at temperature T.
    soft_loss = soft_cross_entropy(student_logits, soft_targets, T)

    # Apply T^2 scaling to the soft-target loss.
    soft_loss = (T ** 2) * soft_loss

    # Compute the standard cross-entropy using the original logits.
    hard_loss = F.cross_entropy(student_logits, labels)

    # Combine the soft-target and hard-label objectives.
    total_loss = soft_loss + hard_weight * hard_loss

    return total_loss

# Step 5 - logit_matching_gradients
def logit_matching_gradients(student_logits, teacher_logits, T):
    """
    Compute the exact and high-temperature approximate gradients
    of the soft-target cross-entropy loss with respect to student logits.

    Args:
        student_logits (torch.Tensor): Student logits of shape
            (batch, classes).
        teacher_logits (torch.Tensor): Teacher logits of the same shape.
        T (float): Positive temperature parameter.

    Returns:
        tuple[torch.Tensor, torch.Tensor]:
            - exact: Exact gradient (q - p) / T.
            - approx: High-temperature approximation
              (z_centered - v_centered) / (N * T^2).
    """
    if T <= 0:
        raise ValueError("Temperature T must be a positive number.")

    if student_logits.shape != teacher_logits.shape:
        raise ValueError(
            "Student and teacher logits must have the same shape."
        )

    # Calculate the temperature-scaled probability distributions.
    q = softmax_with_temperature(student_logits, T)
    p = softmax_with_temperature(teacher_logits, T)

    # Compute the exact gradient for each training example.
    exact = (q - p) / T

    # Get the number of classes.
    num_classes = student_logits.shape[-1]

    # Zero-center the student and teacher logits independently
    # along the class dimension for every training example.
    student_centered = (
        student_logits - student_logits.mean(dim=-1, keepdim=True)
    )

    teacher_centered = (
        teacher_logits - teacher_logits.mean(dim=-1, keepdim=True)
    )

    # Compute the high-temperature gradient approximation.
    approx = (
        student_centered - teacher_centered
    ) / (num_classes * T ** 2)

    return exact, approx

# Step 6 - jitter_images
def jitter_images(images, max_shift=2, generator=None):
    """
    Randomly shift each flattened 28x28 MNIST image vertically
    and horizontally, filling newly exposed areas with zeros.

    Args:
        images (torch.Tensor): Input images of shape (B, 784).
        max_shift (int): Maximum absolute pixel displacement
            in either direction. Defaults to 2.
        generator (torch.Generator, optional): Random number
            generator for reproducible shifts.

    Returns:
        torch.Tensor: Shifted images of shape (B, 784).
    """
    if images.ndim != 2 or images.shape[1] != 784:
        raise ValueError("images must have shape (B, 784).")

    if max_shift < 0:
        raise ValueError("max_shift must be non-negative.")

    batch_size = images.shape[0]

    # Determine the device used by the random number generator.
    random_device = (
        generator.device if generator is not None else images.device
    )

    # Draw vertical shifts first, followed by horizontal shifts.
    # Each shift is an integer in the inclusive range
    # [-max_shift, max_shift].
    dy = torch.randint(
        -max_shift,
        max_shift + 1,
        (batch_size,),
        generator=generator,
        device=random_device
    ).to(images.device)

    dx = torch.randint(
        -max_shift,
        max_shift + 1,
        (batch_size,),
        generator=generator,
        device=random_device
    ).to(images.device)

    # Restore the original 28x28 image dimensions.
    images_2d = images.reshape(batch_size, 28, 28)

    # Add zero padding around every image.
    padded_images = F.pad(
        images_2d,
        (max_shift, max_shift, max_shift, max_shift),
        mode="constant",
        value=0.0
    )

    # Create row and column indices for the shifted images.
    # Subtracting dy and dx determines the corresponding
    # source pixel for each output position.
    rows = (
        torch.arange(28, device=images.device).view(1, 28, 1)
        - dy.view(batch_size, 1, 1)
        + max_shift
    )

    cols = (
        torch.arange(28, device=images.device).view(1, 1, 28)
        - dx.view(batch_size, 1, 1)
        + max_shift
    )

    # Generate batch indices for vectorized image indexing.
    batch_indices = torch.arange(
        batch_size, device=images.device
    ).view(batch_size, 1, 1)

    # Extract the shifted 28x28 regions from the padded images.
    shifted_images = padded_images[
        batch_indices, rows, cols
    ]

    # Flatten the shifted images back to shape (B, 784).
    return shifted_images.reshape(batch_size, 784)

# Step 7 - MLP
import torch.nn as nn


class MLP(nn.Module):
    """
    Multi-Layer Perceptron for MNIST classification.

    Architecture:
        Input (784)
            -> Dropout (p_input)
            -> Fully Connected Layer 1
            -> ReLU
            -> Dropout (p_hidden)
            -> Fully Connected Layer 2
            -> ReLU
            -> Dropout (p_hidden)
            -> Output Layer (10 logits)
    """

    def __init__(self, hidden=100, p_input=0.0, p_hidden=0.0):
        """
        Initialize the MLP architecture.

        Args:
            hidden (int): Number of neurons in each hidden layer.
            p_input (float): Dropout probability for the input layer.
            p_hidden (float): Dropout probability for both hidden layers.
        """
        super().__init__()

        # Store dropout probabilities.
        self.p_input = p_input
        self.p_hidden = p_hidden

        # First fully connected layer: 784 -> hidden.
        self.fc1 = nn.Linear(784, hidden)

        # Second fully connected layer: hidden -> hidden.
        self.fc2 = nn.Linear(hidden, hidden)

        # Output layer: hidden -> 10 classes.
        self.out = nn.Linear(hidden, 10)

    def forward(self, x):
        """
        Perform a forward pass through the network.

        Args:
            x (torch.Tensor): Input images of shape (B, 784).

        Returns:
            torch.Tensor: Classification logits of shape (B, 10).
        """

        # Apply dropout to the input.
        x = F.dropout(
            x,
            p=self.p_input,
            training=self.training
        )

        # First hidden layer: Linear -> ReLU -> Dropout.
        h = self.fc1(x)
        h = F.relu(h)
        h = F.dropout(
            h,
            p=self.p_hidden,
            training=self.training
        )

        # Second hidden layer: Linear -> ReLU -> Dropout.
        h = self.fc2(h)
        h = F.relu(h)
        h = F.dropout(
            h,
            p=self.p_hidden,
            training=self.training
        )

        # Return raw class logits without activation or dropout.
        return self.out(h)

# Step 8 - train_hard
def train_hard(
    model,
    X,
    y,
    steps,
    lr=0.05,
    batch_size=128,
    max_shift=0,
    max_norm=None,
    seed=0
):
    """
    Train a neural network using hard labels and SGD with momentum.

    Supports optional image jittering and max-norm weight constraints.

    Args:
        model (nn.Module): Neural network to train.
        X (torch.Tensor): Training images of shape (n, 784).
        y (torch.Tensor): Integer class labels of shape (n,).
        steps (int): Number of optimization steps.
        lr (float): Learning rate for SGD. Defaults to 0.05.
        batch_size (int): Number of samples per training batch.
        max_shift (int): Maximum pixel displacement for image jittering.
        max_norm (float or None): Maximum allowed L2 norm of each
            incoming weight vector. None disables the constraint.
        seed (int): Random seed for reproducible batch sampling
            and image jittering.

    Returns:
        list[float]: Training loss values recorded at each step.
    """
    if max_norm is not None and max_norm <= 0:
        raise ValueError("max_norm must be positive or None.")

    # Create a dedicated random number generator.
    g = torch.Generator().manual_seed(seed)

    # Initialize SGD with momentum.
    opt = torch.optim.SGD(
        model.parameters(),
        lr=lr,
        momentum=0.9
    )

    # Store training losses.
    losses = []

    # Enable training mode, activating dropout.
    model.train()

    # Perform the specified number of optimization steps.
    for _ in range(steps):

        # Randomly sample a mini-batch with replacement.
        ix = torch.randint(
            0,
            len(X),
            (batch_size,),
            generator=g
        )

        xb = X[ix]
        yb = y[ix]

        # Apply random image translations when requested.
        if max_shift > 0:
            xb = jitter_images(xb, max_shift, g)

        # Forward pass and hard-label cross-entropy loss.
        logits = model(xb)
        loss = F.cross_entropy(logits, yb)

        # Backpropagation and optimizer update.
        opt.zero_grad()
        loss.backward()
        opt.step()

        # Apply max-norm constraints after the optimizer update.
        if max_norm is not None:
            with torch.no_grad():

                # Constrain incoming weight vectors in all three layers.
                for layer in (model.fc1, model.fc2, model.out):

                    # Calculate the L2 norm of every weight row.
                    weight_norms = layer.weight.norm(
                        p=2,
                        dim=1,
                        keepdim=True
                    )

                    # Scale down rows exceeding the maximum norm.
                    scale = torch.clamp(
                        max_norm / weight_norms.clamp_min(
                            torch.finfo(weight_norms.dtype).tiny
                        ),
                        max=1.0
                    )

                    layer.weight.mul_(scale)

        # Record the loss as a Python float.
        losses.append(loss.item())

    return losses


def predict_logits(model, X):
    """
    Generate model logits without computing gradients.

    Args:
        model (nn.Module): Trained neural network.
        X (torch.Tensor): Input images of shape (n, 784).

    Returns:
        torch.Tensor: Predicted logits of shape (n, 10).
    """
    # Switch to evaluation mode to disable dropout.
    model.eval()

    # Disable gradient computation during inference.
    with torch.no_grad():
        logits = model(X)

    return logits


def count_errors(logits, y):
    """
    Count the number of incorrect predictions.

    Args:
        logits (torch.Tensor): Model output logits of shape (n, classes).
        y (torch.Tensor): Ground-truth labels of shape (n,).

    Returns:
        int: Number of incorrectly classified samples.
    """
    # Obtain the predicted class for each sample.
    predictions = logits.argmax(dim=-1)

    # Count predictions that differ from the true labels.
    errors = (predictions != y).sum().item()

    return int(errors)

# Step 9 - train_distilled
def train_distilled(
    student,
    X,
    soft_targets,
    y,
    steps,
    T,
    hard_weight=0.1,
    lr=0.05,
    batch_size=128,
    seed=0
):
    """
    Train a student neural network using knowledge distillation.

    The student learns from the teacher's soft probability distributions
    combined with the original hard labels.

    Args:
        student (nn.Module): Student neural network to train.
        X (torch.Tensor): Transfer images of shape (n, 784).
        soft_targets (torch.Tensor): Teacher's soft probability
            distributions of shape (n, 10).
        y (torch.Tensor): Ground-truth labels of shape (n,).
        steps (int): Number of optimization steps.
        T (float): Temperature used for knowledge distillation.
        hard_weight (float): Weight assigned to the hard-label loss.
            Defaults to 0.1.
        lr (float): Learning rate for SGD. Defaults to 0.05.
        batch_size (int): Number of samples per training batch.
            Defaults to 128.
        seed (int): Random seed for reproducible batch sampling.
            Defaults to 0.

    Returns:
        list[float]: Training loss values recorded at each step.
    """
    # Create a dedicated random number generator.
    g = torch.Generator().manual_seed(seed)

    # Initialize SGD optimizer with momentum.
    opt = torch.optim.SGD(
        student.parameters(),
        lr=lr,
        momentum=0.9
    )

    # Store training losses.
    losses = []

    # Enable training mode.
    student.train()

    # Perform the specified number of optimization steps.
    for _ in range(steps):

        # Randomly sample a mini-batch from the transfer set.
        ix = torch.randint(
            0,
            len(X),
            (batch_size,),
            generator=g
        )

        # Retrieve the corresponding images, soft targets, and labels.
        xb = X[ix]
        soft_batch = soft_targets[ix]
        yb = y[ix]

        # Forward pass through the student network.
        student_logits = student(xb)

        # Compute the combined knowledge distillation loss.
        loss = distillation_loss(
            student_logits,
            soft_batch,
            yb,
            T,
            hard_weight
        )

        # Backpropagation and optimizer update.
        opt.zero_grad()
        loss.backward()
        opt.step()

        # Record the loss as a Python float.
        losses.append(loss.item())

    return losses

# Step 10 - errors_by_class
def omit_digits(X, y, soft_targets, digits):
    """
    Remove examples belonging to specified digit classes from
    the transfer dataset.

    The same filtering mask is applied to images, labels,
    and teacher soft targets to preserve their alignment.

    Args:
        X (torch.Tensor): Input images of shape (n, 784).
        y (torch.Tensor): True labels of shape (n,).
        soft_targets (torch.Tensor): Teacher soft targets of shape (n, 10).
        digits (list[int]): Digit classes to exclude.

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            Filtered images, labels, and soft targets.
    """
    # Convert the omitted digit classes into a tensor on the same device.
    omitted_digits = torch.as_tensor(
        digits,
        dtype=y.dtype,
        device=y.device
    )

    # Keep only examples whose labels are not in the omitted digit list.
    keep_mask = ~torch.isin(y, omitted_digits)

    # Apply the same mask to all three tensors.
    X_kept = X[keep_mask]
    y_kept = y[keep_mask]
    soft_kept = soft_targets[keep_mask]

    return X_kept, y_kept, soft_kept


def errors_by_class(logits, y, n_classes=10):
    """
    Count total classification errors and errors for each true class.

    Args:
        logits (torch.Tensor): Model output logits of shape
            (n, n_classes).
        y (torch.Tensor): Ground-truth labels of shape (n,).
        n_classes (int): Number of output classes. Defaults to 10.

    Returns:
        tuple[int, list[int]]:
            - total: Total number of incorrect predictions.
            - per_class: List containing the number of errors
              for each true class.
    """
    # Obtain predicted class indices.
    predictions = logits.argmax(dim=-1)

    # Identify incorrectly classified examples.
    incorrect = predictions != y

    # Count the total number of classification errors.
    total = int(incorrect.sum().item())

    # Count errors separately for each true class.
    per_class = [
        int((incorrect & (y == c)).sum().item())
        for c in range(n_classes)
    ]

    return total, per_class

# Step 11 - best_bias_shift
def best_bias_shift(logits, y, classes, deltas):
    """
    Find the output-logit bias shift that minimizes classification errors.

    The specified delta is added to the logits of every class in
    `classes`, while all other class logits remain unchanged.

    Args:
        logits (torch.Tensor): Model logits of shape (n, n_classes).
        y (torch.Tensor): Ground-truth labels of shape (n,).
        classes (list[int]): Class indices whose logits should be shifted.
        deltas (list[float]): Candidate bias shifts to evaluate.

    Returns:
        tuple[float, int]:
            - best_delta: Candidate shift producing the fewest errors.
            - best_errors: Minimum number of classification errors.

        If multiple shifts produce the same minimum error, the first
        candidate in `deltas` is selected.
    """
    if not deltas:
        raise ValueError("deltas must contain at least one candidate.")

    # Convert class indices to a tensor on the same device as the logits.
    class_indices = torch.as_tensor(
        classes,
        dtype=torch.long,
        device=logits.device
    )

    best_delta = None
    best_errors = None

    # Evaluate candidate shifts in their original order.
    for delta in deltas:

        # Create a copy so the original logits remain unchanged.
        adjusted_logits = logits.clone()

        # Apply the candidate shift only to the specified classes.
        adjusted_logits[:, class_indices] = (
            adjusted_logits[:, class_indices] + delta
        )

        # Count classification errors using the previously implemented
        # errors_by_class() function from Step 10.
        total_errors, _ = errors_by_class(
            adjusted_logits,
            y,
            n_classes=logits.shape[-1]
        )

        # Update the best result only when strictly fewer errors occur.
        # Using < instead of <= preserves the first candidate on ties.
        if best_errors is None or total_errors < best_errors:
            best_delta = delta
            best_errors = total_errors

    return best_delta, best_errors


def shift_output_bias(model, classes, delta):
    """
    Shift the output biases of selected classes in a trained MLP.

    The adjustment is performed in place without tracking gradients.

    Args:
        model (MLP): Trained neural network.
        classes (list[int]): Output class indices to adjust.
        delta (float): Amount to add to the selected biases.

    Returns:
        None
    """
    # Convert class indices to a tensor on the bias device.
    class_indices = torch.as_tensor(
        classes,
        dtype=torch.long,
        device=model.out.bias.device
    )

    # Modify the selected output biases without tracking gradients.
    with torch.no_grad():
        model.out.bias[class_indices] += delta

