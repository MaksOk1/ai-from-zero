import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

data = np.load("xor_single_preceptron.npz")
W, b = data['W'], data['b']

def predict(x):
    final_input = np.dot(x, W) + b
    final_output = sigmoid(final_input)
    return final_output

inputs = np.array([[0, 0], [0, 1], [1, 0], [0, 1], [0, 1], [0, 0]])

print(predict(inputs))