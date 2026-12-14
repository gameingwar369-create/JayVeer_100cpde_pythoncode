# ============================================================================
# AIM:
# To see how the learning rate affects training of the neural network.
# ============================================================================

# ============================================================================
# OBJECTIVE:
# 1.This practical aims to see how the learning rate changes training of the
# neural network. 
# 2.I train the same network with the same data and the same
# number of epochs, changing only the learning rate between runs. 
# 3.I record
# the training loss after the fixed epochs and check whether a run looks
# unstable or not convergent, then pick the learning rate that works best.
# ============================================================================

# ============================================================================
# THEORY:
# A neural network is trained by gradient descent: every step updates the
# weights: theta = theta - lr * grad(L), where grad(L) is the gradient of
# the loss L and lr is the learning rate. The learning rate scales the size
# of each update.
#  - Too small: the network converges, but slowly (many epochs needed).
#  - Too large: the update overshoots the minimum; the loss can oscillate or
#    even diverge (become NaN/Inf).
# This exercise keeps everything identical (network, data, epochs, loss
# function) and only varies lr, so the loss curves can be compared directly.
# We use a small MLP:  input to hidden (tanh) to output (sigmoid) with binary
# cross-entropy loss, trained by full-batch gradient descent.
# ============================================================================

# ============================================================================
# CODE:
# ============================================================================
import numpy as np

# Fixed settings (same network and data for every learning rate)
SEED = 42
N_SAMPLES = 256
N_FEATURES = 8
HIDDEN_UNITS = 16
EPOCHS = 500
LEARNING_RATES = [0.001, 0.01, 0.1, 1.0]


def make_data(n_samples, n_features, seed):
    """Synthetic binary classification dataset (separable by a random line)."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_samples, n_features))
    w = rng.normal(size=n_features)
    y = (X @ w > 0).astype(float).ravel()
    return X, y


def init_params(n_features, hidden_units, seed):
    """One fixed initialisation (same start point for every learning rate)."""
    rng = np.random.default_rng(seed)
    W1 = rng.normal(scale=0.5, size=(n_features, hidden_units))
    b1 = np.zeros(hidden_units)
    W2 = rng.normal(scale=0.5, size=(hidden_units, 1))
    b2 = np.zeros(1)
    return [W1, b1, W2, b2]


def forward(X, params):
    """MLP forward pass: X to tanh hidden, then sigmoid output."""
    W1, b1, W2, b2 = params
    Z1 = X @ W1 + b1
    A1 = np.tanh(Z1)
    Z2 = A1 @ W2 + b2
    A2 = 1.0 / (1.0 + np.exp(-np.clip(Z2, -50, 50)))
    return A2, (Z1, A1)


def train_loss(X, y, params):
    """Binary cross-entropy loss of the network on the training set."""
    A2, _ = forward(X, params)
    ycol = y.reshape(-1, 1)
    p = np.clip(A2, 1e-12, 1 - 1e-12)
    return float(-np.mean(ycol * np.log(p) + (1 - ycol) * np.log(1 - p)))


def train(X, y, params, lr, epochs):
    """Train the network with gradient descent for a fixed number of epochs.

    Returns the final params, the loss before any update, and the loss after
    every epoch.
    """
    baseline = train_loss(X, y, params)
    losses = []
    for _ in range(epochs):
        W1, b1, W2, b2 = params
        A2, (Z1, A1) = forward(X, params)
        n = len(y)
        # Backpropagation: dLoss/dOutput etc.
        dZ2 = (A2 - y[:, None]) / n
        dW2 = A1.T @ dZ2
        db2 = dZ2.sum(axis=0)
        dA1 = dZ2 @ W2.T
        dZ1 = dA1 * (1 - A1 ** 2)
        dW1 = X.T @ dZ1
        db1 = dZ1.sum(axis=0)
        params = [W1 - lr * dW1, b1 - lr * db1, W2 - lr * dW2, b2 - lr * db2]
        losses.append(train_loss(X, y, params))
    return params, baseline, losses


def unstable_or_not_convergent(baseline, final):
    """Unstable or non-convergent when the loss becomes NaN/Inf (blows up) or
    ends worse than where training started."""
    if not np.isfinite(final):
        return True
    if baseline <= 0:
        return True
    return final > baseline


def main():
    X, y = make_data(N_SAMPLES, N_FEATURES, SEED)

    print("Network: MLP  {} to {} (tanh) to 1 (sigmoid)".format(N_FEATURES, HIDDEN_UNITS))
    print("Dataset: {} samples, {} features (binary classification)".format(N_SAMPLES, N_FEATURES))
    print("Epochs per run (fixed): {}".format(EPOCHS))
    print()

    header = "{:>8} {:>16} {:>16} {:>12}".format("LR", "Initial Loss", "Final Loss", "Unstable?")
    print(header)
    print("-" * len(header))

    results = []
    for lr in LEARNING_RATES:
        params = init_params(N_FEATURES, HIDDEN_UNITS, SEED)
        _, baseline, losses = train(X, y, params, lr, EPOCHS)
        final = losses[-1]
        unstable = unstable_or_not_convergent(baseline, final)
        results.append({"lr": lr, "initial": baseline, "final": final, "unstable": unstable})
        flag = "Yes" if unstable else "No"
        print("{:>8.3f} {:>16.6f} {:>16.6f} {:>12}".format(lr, baseline, final, flag))

    print()
    stable = [r for r in results if not r["unstable"]]
    if stable:
        best = min(stable, key=lambda r: r["final"])
    else:  # fallback: the run with the lowest final loss
        best = min(results, key=lambda r: r["final"])
    print("Most suitable learning rate (lowest stable final loss):", best["lr"])


if __name__ == "__main__":
    main()
# ============================================================================

# ============================================================================
# CODE EXPLAIN:
# - Constants: SEED=42, N_SAMPLES=256, N_FEATURES=8, HIDDEN_UNITS=16,
#   EPOCHS=500 and LEARNING_RATES=[0.001, 0.01, 0.1, 1.0].
# - make_data: builds a synthetic binary dataset with N_SAMPLES points and
#   N_FEATURES features; the target is a random line, so the classes are
#   separable.
# - init_params: returns the initial weights and biases of the network
#   (W1 of shape 8x16, b1, W2 of shape 16x1, b2), same for every run.
# - forward: MLP pass: Z1 = X@W1 + b1, A1 = tanh(Z1), Z2 = A1@W2 + b2,
#   A2 = sigmoid(Z2).
# - train_loss: binary cross-entropy loss of the network on the training set.
# - train: full-batch gradient descent for EPOCHS epochs; each step updates
#   W1, b1, W2, b2 by the learning rate times the gradient. Returns the loss
#   before any update and the loss after every epoch.
# - unstable_or_not_convergent: flags a run if the loss is NaN/Inf or ends
#   worse than the starting loss.
# - main: trains once per learning rate and prints the table of final losses
#   plus the most suitable rate.
# ============================================================================

# ============================================================================
# RUN BLOCKS (run these parts separately, like cells in a notebook):
# --- Run block 1: build the dataset ---
X, y = make_data(N_SAMPLES, N_FEATURES, SEED)

# --- Run block 2: initialise the network (same start for every run) ---
params = init_params(N_FEATURES, HIDDEN_UNITS, SEED)

# --- Run block 3: train one learning rate (change 0.01 as you like) ---
params, baseline, losses = train(X, y, params, 0.01, EPOCHS)
print("baseline:", round(baseline, 6), "final:", round(losses[-1], 6),
      "unstable:", unstable_or_not_convergent(baseline, losses[-1]))

# --- Run block 4: train every learning rate and print the table ---
for lr in LEARNING_RATES:
    _, base, ls = train(X, y, init_params(N_FEATURES, HIDDEN_UNITS, SEED), lr, EPOCHS)
    print("lr", lr, "final", round(ls[-1], 6),
          "unstable", unstable_or_not_convergent(base, ls[-1]))
# ============================================================================

# ============================================================================
# APPLICATION:
# This experiment is practical for everyday model work: when a new model is
# trained, start by sweeping the learning rate like this and pick the smallest
# rate that still reduces the loss quickly. High rates are useful when time
# is short but risk divergence; tiny rates are safe but may be too slow.
# ============================================================================

# ============================================================================
# CONCLUSION:
# ============================================================================
# From the run (fixed network, fixed dataset, 500 epochs for every run):
# - Baseline (pre-training) loss is identical for all runs: 0.514912, because
#   every run starts from the same fixed initialisation.
# - LR 0.001: final loss 0.436171
# - LR 0.010: final loss 0.224625
# - LR 0.100: final loss 0.061365
# - LR 1.000: final loss 0.006890, the lowest final loss
# Every run converged (the loss decreased from the baseline), so no learning
# rate was flagged as unstable or non-convergent by the check in
# `unstable_or_not_convergent` (NaN/Inf loss, or final loss worse than the
# baseline).
# Most suitable learning rate: 1.0, because it reached the lowest final loss.
# Observation: with this easy dataset larger rates also converge, and they
# reach very low loss faster; on other tasks larger rates risk overshooting,
# which is why the series 0.001..1.0 was run and the stability of each was
# checked.
# ============================================================================

