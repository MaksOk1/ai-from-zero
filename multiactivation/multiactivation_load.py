import numpy as np
import functools

# Decorator for prediction output thresholding
def prediction(f):
    @functools.wraps(f)
    def wrap(*args, **kwargs):  
        # print("Before execution")  # Pre-function execution  
        result = (f(*args, **kwargs) > 0.5).astype(int)
        return result
        # print("After execution")   # Post-function execution
    # wrap._unwrap = f 
    return wrap

# Activation functions
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def tanh(x):
    return np.tanh(x)

def relu(x):
    return np.maximum(0, x)

def leaky_relu(x, alpha=0.01):
    return np.where(x > 0, x, alpha * x)

def gelu(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.44715 * x**3)))

def silu(x):
    return x / (1 + np.exp(-x))

# Wrapper activate function
def activate(x, activation: str):
    if activation == "sigmoid":
        return sigmoid(x)
    elif activation == "tanh":
        return tanh(x)
    elif activation == "relu":
        return relu(x)
    elif activation == "leaky_relu":
        return leaky_relu(x)
    elif activation == "gelu":
        return gelu(x)
    else:
        raise ValueError("Unsupported activation function")

# Prediction function
@prediction
def predict(x, activation: str):
    if activation == "sigmoid":
        act = lambda z: sigmoid(z)
    elif activation == "tanh":
        act = lambda z: tanh(z)
    elif activation == "relu":
        act = lambda z: relu(z)
    elif activation == "leaky_relu":
        act = lambda z: leaky_relu(z)
    elif activation == "gelu":
        act = lambda z: gelu(z)
    elif activation == "silu":
        act = lambda z: silu(z)
    else:
        raise ValueError("Unsupported activation function")

    # Load trained weights and biases   
    data = np.load(f"xor_weights_{activation}.npz")
    W1, b1, W2, b2 = data["W1"], data["b1"], data["W2"], data["b2"]

    _hidden_input = np.dot(x, W1) + b1
    hidden = act(_hidden_input)
    _final_input = np.dot(hidden, W2) + b2
    output = act(_final_input)
    # hidden_input = np.dot(x, W1) + b1
    # hidden_output = activate(hidden_input)
    
    # final_input = np.dot(hidden_output, W2) + b2
    # final_output = activate(final_input)
    return output

# Test predictions
inputs = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [0, 1],
    [0, 1],
    [0, 0],
    [1, 1],
])

for act in ["sigmoid", "tanh", "relu", "leaky_relu", "gelu", "silu"]:
    print(f"Activation: {act}")
    for x in inputs:
        print(f"Input: {x}, Predicted Output: {predict(x, activation=act)}\t(accuracy/surance: {predict.__wrapped__(x, activation=act)})")
    if act != "silu": print("\n")
    
# print("\n\n\n\n")
# print(predict(inputs, activation=activation))