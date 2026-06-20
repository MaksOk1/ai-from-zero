import numpy as np
import os
from pathlib import Path

model = "slp"   # Single Layer Preceptron
gate = "and"    # Logic Gate

save_dir = "/home/maksok1/projects/ai-from-zero/ALU/weights"
filename = f"{gate}_{model}.npz"

full_path = os.path.join(save_dir, filename)

save_path = Path(full_path)
save_path.parent.mkdir(parents=True, exist_ok=True)


# Activation function
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# Derivative for learning
def sigmoid_derivative(x):
    return x * (1 - x)

inputs = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1],
])

outputs = np.array([[0], [0], [0], [1]]) # Will work with linear action to predict, if "(1, 1) = 0" - multi preceptron layer model needed

# Initialize weights randomly with mean 0
np.random.seed(42)
weights = np.random.rand(2, 1)
bias = np.random.rand(1)

learning_rate = 0.1

for epoch in range(10000):
    # Forward propagation
    z = np.dot(inputs, weights) + bias
    predictions = sigmoid(z)

    # Compute the error
    error = outputs - predictions

    # Backpropagation
    d_predictions = error * sigmoid_derivative(predictions)
    weights += np.dot(inputs.T, d_predictions) * learning_rate
    bias += np.sum(d_predictions) * learning_rate

np.savez(save_path, W=weights, b=bias)

# Testing the trained model
print("Final weights after training:")
print(sigmoid(np.dot(inputs, weights) + bias))