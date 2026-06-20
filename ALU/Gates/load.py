import numpy as np
import os
from pathlib import Path
import functools

# Decorator for prediction output thresholding
def prediction(f):
    @functools.wraps(f)
    def wrap(*args, **kwargs):  
        result = (f(*args, **kwargs) > 0.5).astype(int)
        return result
    # wrap._unwrap = f  # For unwrapping without functools
    return wrap

model_gates_map = {
    "slp": ["and", "or"],
    "mlp": ["xor"],
}

save_dir = "/home/maksok1/projects/ai-from-zero/ALU/weights"
Path(save_dir).mkdir(parents=True, exist_ok=True)

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def silu(x):
    return x / (1 + np.exp(-x))

@prediction
def predict_slp(x, Weights, bias):
    final_input = np.dot(x, Weights) + bias
    final_output = sigmoid(final_input)
    return final_output

@prediction
def predict_mlp(x, W1, W2, b1, b2):
    act = lambda a: silu(a)
    _hidden_input = np.dot(x, W1) + b1
    hidden = act(_hidden_input)
    _final_output = np.dot(hidden, W2) + b2
    final = act(_final_output)
    return final


inputs = [[0, 0], [0, 1], [1, 0], [1, 1]]


for model_name, gates_list in model_gates_map.items():
    for gate_name in gates_list:
        filename = f"{gate_name}_{model_name}.npz"
        full_path = os.path.join(save_dir, filename)

        save_path = Path(full_path)

        try:

            # Виконуємо передбачення
            print(f"Gate: {gate_name}, model: {model_name}, input: {inputs}")
            for input in inputs:
                # Передаємо один рядок (один вхід) до функції predict
                if model_name == "mlp":
                    data = np.load(save_path)
                    W1, b1, W2, b2 = data["W1"], data["b1"], data["W2"], data["b2"]
                    prediction_out = predict_mlp(input, W1=W1, W2=W2, b1=b1, b2=b2)
                else:
                    data = np.load(save_path)
                    Weights, bias = data["W"], data["b"]
                    prediction_out = predict_slp(input, Weights=Weights, bias=bias)
                print(prediction_out, end="\n")
        except FileNotFoundError:
            print(f"File not found: {full_path}. Skipping this combination.")
        except Exception as e:
            print(f"An error occurred with file {full_path}: {e}")

        # data = np.load(save_path)
        # Weights, bias = data["W"], data["b"]