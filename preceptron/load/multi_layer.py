import numpy as np
# from mlp import sigmoid

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

data = np.load("xor_weights.npz")
W1, b1, W2, b2 = data["W1"], data["b1"], data["W2"], data["b2"]

def predict(x):
    hidden_input = np.dot(x, W1) + b1
    hidden_output = sigmoid(hidden_input)
    
    final_input = np.dot(hidden_output, W2) + b2
    final_output = sigmoid(final_input)
    return final_output

inputs = np.array([[0, 0], [0, 1], [1, 0], [0, 1], [0, 1], [0, 0]])

print(predict(inputs))

# print(predict)