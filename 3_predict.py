import numpy as np

# ── Load saved normalization + weights ────────────────────────────────────────
mean = np.load("norm_mean.npy")
std = np.load("norm_std.npy")
lr_wb = np.load("lr_weights.npy")  # last element is bias

lr_w = lr_wb[:-1]
lr_b = lr_wb[-1]

nn_params = np.load("nn_params.npy", allow_pickle=True).item()

# ── Define the new movie ───────────────────────────────────────────────────────
# Example: a big summer blockbuster
new_movie = {
    "title": "My New Blockbuster",
    "budget": 200_000_000,  # $200M
    "runtime": 142,  # minutes
    "release_year": 2025,
    "release_month": 7,  # July (summer)
}

# Preprocess exactly as training data
log_budget = np.log1p(new_movie["budget"])
x_raw = np.array(
    [
        [
            log_budget,
            new_movie["runtime"],
            new_movie["release_year"],
            new_movie["release_month"],
        ]
    ]
)

x_norm = (x_raw - mean) / std

# ── Linear Regression prediction ──────────────────────────────────────────────
lr_pred_log = x_norm @ lr_w + lr_b
lr_pred_rev = np.expm1(lr_pred_log)
print(f"Linear Regression → predicted revenue: ${lr_pred_rev[0]:,.0f}")


# ── Neural Network prediction ──────────────────────────────────────────────────
def relu(z):
    return np.maximum(0, z)


def nn_predict(X, params):
    A = X
    n_layers = len(params) // 2
    for i in range(n_layers - 1):
        Z = A @ params[f"W{i}"] + params[f"b{i}"]
        A = relu(Z)
    i = n_layers - 1
    Z = A @ params[f"W{i}"] + params[f"b{i}"]
    return Z.squeeze()


nn_pred_log = nn_predict(x_norm, nn_params)
nn_pred_rev = np.expm1(nn_pred_log)
print(f"Neural Network     → predicted revenue: ${float(nn_pred_rev):,.0f}")
