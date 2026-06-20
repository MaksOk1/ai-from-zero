import numpy as np

'''

INPUT (x_t) -> HIDDEN (memory) -> Softmax (output computation) -> OUTPUT

'''

text = "Привіт, світ! Я придумав, зробив та оприлюднив інформацію"

chars = sorted(list(set(text)))
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for ch, i in stoi.items()}
vocab_size = len(chars)

def one_hot(index, size):
    vec = np.zeros(size)
    vec[index] = 1.0
    return vec

# Hyperparameters
hidden_size = 16
lr = 0.01
np.random.seed(52)

if __name__ == "__main__":
    # Weights initialization
    Wx = np.random.randn(hidden_size, vocab_size) * 0.01
    Wh = np.random.randn(hidden_size, hidden_size) * 0.01
    Wy = np.random.randn(vocab_size, hidden_size) * 0.01

    bh = np.zeros((hidden_size, 1))
    by = np.zeros((vocab_size, 1))

    # Data preparation
    encoded = [stoi[ch] for ch in text]

    # print("Encoded Text:", encoded)

    # Forward pass + Backward pass (Training)
    def forward_backward(inputs, targets, hprev):
        xs, hs, ys, ps = {}, {}, {}, {}
        hs[-1] = np.copy(hprev)
        loss = 0

        # Forward pass
        for t in range(len(inputs)):
            xs[t] = one_hot(inputs[t], vocab_size).reshape(-1, 1)
            hs[t] = np.tanh(np.dot(Wx, xs[t]) + np.dot(Wh, hs[t-1]) + bh)
            ys[t] = np.dot(Wy, hs[t]) + by
            ps[t] = np.exp(ys[t]) / np.sum(np.exp(ys[t])) # softmax
            loss += -np.log(ps[t][targets[t], 0])
        
        # Backward pass
        dWx, dWh, dWy = np.zeros_like(Wx), np.zeros_like(Wh), np.zeros_like(Wy)
        dbh, dby = np.zeros_like(bh), np.zeros_like(by)
        dhnext = np.zeros_like(hs[0])

        for t in reversed(range(len(inputs))):
            dy = np.copy(ps[t])
            dy[targets[t]] -= 1
            dWy += np.dot(dy, hs[t].T)
            dby += dy
            dh = np.dot(Wy.T, dy) + dhnext
            dhraw = (1 - hs[t] * hs[t]) * dh # tanh'
            dbh += dhraw
            dWx += np.dot(dhraw, xs[t].T)
            dWh += np.dot(dhraw, hs[t-1].T)
            dhnext = np.dot(Wh.T, dhraw)

        # Clipping (щоб не вибухали градієнти)
        for dparam in [dWx, dWh, dWy, dbh, dby]:
            np.clip(dparam, -5, 5, out=dparam)
        
        return loss, dWx, dWh, dWy, dbh, dby, hs[len(inputs)-1]

    # Training (learning)
    epochs = 50001
    hprev = np.zeros((hidden_size, 1))

    for epoch in range(epochs):
        inputs = encoded[:-1]
        targets = encoded[1:]

        loss, dWx, dWh, dWy, dbh, dby, hprev = forward_backward(inputs, targets, hprev)

        Wx -= lr * dWx
        Wh -= lr * dWh
        Wy -= lr * dWy
        bh -= lr * dbh
        by -= lr * dby

        if epoch % (epochs // 100) == 0:
            print(f"Percentage is {(epoch / epochs * 100):.2f}%, Loss: {loss} (epoch {epoch})\n")

    np.savez(f"rrn_weights.npz", Wx=Wx, bh=bh, Wh=Wh, by=by, Wy=Wy)