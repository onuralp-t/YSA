import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ── 1. Load TRAINING data only ────────────────────────────────────────────────
df = pd.read_csv("movies_train.csv").dropna()  # ← changed

features = ["log_budget", "runtime", "release_year", "release_month"]
X_train = df[features].values
y_train = df["log_revenue"].values

# No split here — the test set already lives in movies_test.csv

# ── 2. Normalize using TRAINING statistics only ───────────────────────────────
# Never compute mean/std from test data — that would be data leakage
mean = X_train.mean(axis=0)
std = X_train.std(axis=0)

X_train_n = (X_train - mean) / std

np.save("norm_mean.npy", mean)
np.save("norm_std.npy", std)


# ── 3. Linear Regression (unchanged) ─────────────────────────────────────────
class LinearRegression:
    def __init__(self, lr=0.01, epochs=1000):
        self.lr = lr
        self.epochs = epochs
        self.losses = []

    def fit(self, X, y):
        N, D = X.shape
        self.w = np.zeros(D)
        self.b = 0.0

        for epoch in range(self.epochs):
            y_pred = X @ self.w + self.b
            loss = np.mean((y_pred - y) ** 2)
            self.losses.append(loss)

            dL_dy = 2 * (y_pred - y) / N
            dw = X.T @ dL_dy
            db = dL_dy.sum()

            self.w -= self.lr * dw
            self.b -= self.lr * db

    def predict(self, X):
        return X @ self.w + self.b


lr_model = LinearRegression(lr=0.05, epochs=2000)
lr_model.fit(X_train_n, y_train)


# ── 4. Neural Network (unchanged) ────────────────────────────────────────────
class NeuralNet:
    def __init__(self, layer_sizes, lr=0.001, epochs=3000):
        self.lr = lr
        self.epochs = epochs
        self.losses = []
        self.params = {}

        for i in range(len(layer_sizes) - 1):
            fan_in = layer_sizes[i]
            self.params[f"W{i}"] = np.random.randn(
                fan_in, layer_sizes[i + 1]
            ) * np.sqrt(2 / fan_in)
            self.params[f"b{i}"] = np.zeros(layer_sizes[i + 1])

    def relu(self, z):
        return np.maximum(0, z)

    def relu_grad(self, z):
        return (z > 0).astype(float)

    def forward(self, X):
        self.cache = {"A0": X}
        A = X
        n_layers = len(self.params) // 2

        for i in range(n_layers - 1):
            Z = A @ self.params[f"W{i}"] + self.params[f"b{i}"]
            A = self.relu(Z)
            self.cache[f"Z{i + 1}"] = Z
            self.cache[f"A{i + 1}"] = A

        i = n_layers - 1
        Z = A @ self.params[f"W{i}"] + self.params[f"b{i}"]
        self.cache[f"Z{i + 1}"] = Z
        self.cache[f"A{i + 1}"] = Z
        return Z.squeeze()

    def backward(self, y):
        N = y.shape[0]
        n_layers = len(self.params) // 2
        grads = {}

        dA = 2 * (self.cache[f"A{n_layers}"].squeeze() - y) / N
        dZ = dA.reshape(-1, 1)

        for i in reversed(range(n_layers)):
            A_prev = self.cache[f"A{i}"]
            grads[f"W{i}"] = A_prev.T @ dZ
            grads[f"b{i}"] = dZ.sum(axis=0)
            if i > 0:
                dA_prev = dZ @ self.params[f"W{i}"].T
                dZ = dA_prev * self.relu_grad(self.cache[f"Z{i}"])

        return grads

    def fit(self, X, y):
        for epoch in range(self.epochs):
            y_pred = self.forward(X)
            loss = np.mean((y_pred - y) ** 2)
            self.losses.append(loss)
            grads = self.backward(y)

            for i in range(len(self.params) // 2):
                self.params[f"W{i}"] -= self.lr * grads[f"W{i}"]
                self.params[f"b{i}"] -= self.lr * grads[f"b{i}"]

    def predict(self, X):
        return self.forward(X)


nn_model = NeuralNet(layer_sizes=[4, 64, 32, 1], lr=0.001, epochs=3000)
nn_model.fit(X_train_n, y_train)


# ── 5. Training-only metrics (sanity check, not final evaluation) ─────────────
def rmse(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


def r_squared(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return 1 - ss_res / ss_tot


print("── Training-set performance (not final — run 4_evaluate.py for real results) ──")
for name, model in [("Linear Regression", lr_model), ("Neural Network", nn_model)]:
    pred = model.predict(X_train_n)
    print(
        f"  {name}  RMSE: {rmse(y_train, pred):.4f}   R²: {r_squared(y_train, pred):.4f}"
    )

# ── 6. Save weights ───────────────────────────────────────────────────────────
np.save("lr_weights.npy", np.append(lr_model.w, lr_model.b))
np.save("nn_params.npy", nn_model.params, allow_pickle=True)

# ── 7. Loss curves ────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(lr_model.losses)
axes[0].set_title("Linear Regression — Training Loss")
axes[0].set_xlabel("Epoch")
axes[1].plot(nn_model.losses)
axes[1].set_title("Neural Network — Training Loss")
axes[1].set_xlabel("Epoch")
plt.tight_layout()
plt.savefig("loss_curves.png", dpi=150)
plt.show()
