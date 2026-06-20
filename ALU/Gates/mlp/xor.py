import numpy as np
import os
from pathlib import Path

'''
Here is:

INPUT (2) -> Hidden Layer (2, Activation) -> OUTPUT (1)

One layer hidden MLP to approximate the XOR function.
This is interesting because XOR is not linearly separable, so a single-layer (*1) perceptron cannot solve it.

*1:
(INPUT -> OUTPUT)


Added model convergence check based on change in loss value.

Available activation functions:
- sigmoid
- tanh
- relu
- leaky_relu
- gelu
- silu
'''

model = "mlp"
gate = "xor"

save_dir = "/home/maksok1/projects/ai-from-zero/ALU/weights"
filename = f"{gate}_{model}.npz"

full_path = os.path.join(save_dir, filename)

save_path = Path(full_path)
save_path.parent.mkdir(parents=True, exist_ok=True)

activation = "silu"

# Derivative of GELU
def derivative_gelu(x):
    c = np.sqrt(2 / np.pi)
    i = 0.044715
    inner = c * (x + i * x**3)
    return 0.5 * (1 + np.tanh(inner)) + 0.5 * x * (1 - np.tanh(inner)**2) * c * (1 + 3 * i * x**2)

def derivative_silu(x):
    numerator = 1 + np.exp(-x) + x * np.exp(-x)
    denominator = (1 + np.exp(-x))**2
    return numerator / denominator

# Functions
def activate(x):
    if activation == "sigmoid":
        return 1 / (1 + np.exp(-x))
    elif activation == "tanh":
        return np.tanh(x)
    elif activation == "relu":
        return np.maximum(0, x)
    elif activation == "leaky_relu":
        return np.where(x > 0, x, 0.01 * x)
    elif activation == "gelu":
        return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.44715 * x**3)))
    elif activation == "silu": # Swish
        return x / (1 + np.exp(-x))
    else:
        raise ValueError("Unsupported activation function")

def activate_derivative(x):
    if activation == "sigmoid":
        return x * (1 - x)
    elif activation == "tanh":
        return 1 - np.tanh(x)**2
    elif activation == "relu":
        return np.where(x > 0, 1, 0)
    elif activation == "leaky_relu":
        return np.where(x > 0, 1, 0.01)
    elif activation == "gelu":
        return derivative_gelu(x)
    elif activation == "silu": # Swish
        return derivative_silu(x)
    else:
        raise ValueError("Unsupported activation function")

# Data
inputs = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1],
])
outputs = np.array([
    [0],
    [1],
    [1],
    [0],
])

# Initialize weights and bias
np.random.seed(1)
# rs = RandomState(MT19937(SeedSequence(555)))
# W1 = rs.randn(2, 2)
W1 = np.random.randn(2, 2)
b1 = np.zeros((1, 2))
# W2 = rs.randn(2, 1)
W2 = np.random.randn(2, 1)
b2 = np.zeros((1, 1))

lr = 1e-3
previous_loss = np.inf
tolerance = 1e-10

# Training loop
training_epochs = 1000001
for epoch in range(training_epochs):
    hidden_input = np.dot(inputs, W1) + b1
    hidden_output = activate(hidden_input)
    final_input = np.dot(hidden_output, W2) + b2
    final_output = activate(final_input)

    error = outputs - final_output

    d_output = error * activate_derivative(final_output)
    d_hidden = np.dot(d_output, W2.T) * activate_derivative(hidden_output)

    W2 += np.dot(hidden_output.T, d_output) * lr
    b2 += np.sum(d_output, axis=0, keepdims=True) * lr
    W1 += np.dot(inputs.T, d_hidden) * lr
    b1 += np.sum(d_hidden, axis=0, keepdims=True) * lr

    if epoch % (training_epochs // 200) == 0:
        loss = np.mean(np.square(error))
        print(f"Percentage is {epoch / training_epochs * 100:.2f}%, Loss: {loss} (epoch {epoch})\n")
        delta_loss = abs(previous_loss - loss)
        if delta_loss < tolerance:
            print(f"Model converged at epoch {epoch}. Change in loss: {delta_loss:.10f}")
            break
        previous_loss = loss

# Save weights
np.savez(save_path, W1=W1, b1=b1, W2=W2, b2=b2)

# Results
print("Results after training:")
print(final_output)


# View final weights
print("Final weights after training:")
print("W1:", W1)
print("b1:", b1)
print("W2:", W2)
print("b2:", b2)