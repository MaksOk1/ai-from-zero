import numpy as np
from main import text

# text = "Привіт, світ! Думаючи над цим, я придумав!"

chars = sorted(list(set(text)))
stoi = {
    ch: i for i, ch in enumerate(chars)
}
itos = {
    i: ch for ch, i in stoi.items()
}

vocab_size = len(chars)
text_size = len(text)

def one_hot(index, size):
    vec = np.zeros(size)
    vec[index] = 1.0
    return vec

data = np.load(f"rrn_weights.npz")
Wx, bh, Wh, by, Wy = data["Wx"], data["bh"], data["Wh"], data["by"], data["Wy"]

def sample(h, seed_idx, n):
    x = one_hot(seed_idx, vocab_size).reshape(-1, 1)
    output = []

    for t in range(n):
        h = np.tanh(np.dot(Wx, x) + np.dot(Wh, h))
        y = np.dot(Wy, h) + by
        p = np.exp(y) / np.sum(np.exp(y))
        idx = np.random.choice(range(vocab_size), p=p.ravel())
        x = one_hot(idx, vocab_size).reshape(-1, 1)
        output.append(itos[idx])
    return "".join(output)

hidden_size = 16

print("\n\nGeneration: ", sample(np.zeros((hidden_size, 1)), stoi['П'], text_size - 1))