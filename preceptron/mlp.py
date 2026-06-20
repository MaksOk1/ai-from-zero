import numpy as np
import sys

def training_output(error: float, epoch: int, the_way: bool = True):
    loss = np.mean(np.square(error))
    status = (
        f"\rPercentage is {epoch / 1000000 * 100:.2f}%,\t"
        f"Loss: {loss}\t(epoch: {epoch})"
    )
    if the_way:
        print(status, end='')
        sys.stdout.flush()
        return
    print(status)


# Functions
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    return x * (1 - x)

# Inputs
inputs = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1],
])

# Outputs
outputs = np.array([
    [0],
    [1],
    [1],
    [0],
])

# Initialize weights and bias
np.random.seed(42)
W1 = np.random.rand(2, 2)
b1 = np.random.rand(1, 2)
W2 = np.random.rand(2, 1)
b2 = np.random.rand(1, 1)
lr = 0.1

# Training loop
training_epochs = 1000001
for epoch in range(training_epochs):
    # Forward propagation
    hidden_input = np.dot(inputs, W1) + b1
    hidden_output = sigmoid(hidden_input)

    final_input = np.dot(hidden_output, W2) + b2
    final_output = sigmoid(final_input)

    # Error calc
    error = outputs - final_output

    # Backpropagation
    d_output = error * sigmoid_derivative(final_output)
    d_hidden = np.dot(d_output, W2.T) * sigmoid_derivative(hidden_output)

    # Update weights and biases
    W2 += np.dot(hidden_output.T, d_output) * lr
    b2 += np.sum(d_output, axis=0, keepdims=True) * lr
    W1 += np.dot(inputs.T, d_hidden) * lr
    b1 += np.sum(d_hidden, axis=0, keepdims=True) * lr

    if epoch % 10000 == 0:
        training_output(error=error, epoch=epoch)
    if epoch == training_epochs:
        print("Training complete.")


np.savez("xor_weights.npz", W1=W1, b1=b1, W2=W2, b2=b2)

# Results
print("Results after training:")
print(final_output)


# Testing the trained model
print("Final weights after training:")
print("W1:", W1)
print("b1:", b1)
print("W2:", W2)
print("b2:", b2)