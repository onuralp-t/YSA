import numpy as np
import pandas as pd

# ── Load the test set (movies the models have never seen) ─────────────────────
df = pd.read_csv("movies_test.csv").dropna()

features = ["log_budget", "runtime", "release_year", "release_month"]
X_test = df[features].values
y_test = df["log_revenue"].values

# ── Apply the SAME normalization from training (never recompute from test) ─────
mean = np.load("norm_mean.npy")
std = np.load("norm_std.npy")
X_test_n = (X_test - mean) / std

# ── Reconstruct linear regression ─────────────────────────────────────────────
lr_wb = np.load("lr_weights.npy")
lr_w, lr_b = lr_wb[:-1], lr_wb[-1]

# ── Reconstruct neural network ─────────────────────────────────────────────────
nn_params = np.load("nn_params.npy", allow_pickle=True).item()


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


# ── Metrics ───────────────────────────────────────────────────────────────────
def rmse(y_true, y_pred):
    return np.sqrt(np.mean((y_true - y_pred) ** 2))


def r_squared(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return 1 - ss_res / ss_tot


def mean_abs_pct_error(y_true_log, y_pred_log):
    # Convert back to raw revenue for an intuitive error %
    y_true_raw = np.expm1(y_true_log)
    y_pred_raw = np.expm1(y_pred_log)
    return np.mean(np.abs(y_true_raw - y_pred_raw) / y_true_raw) * 100


print(f"{'Model':<22} {'RMSE (log $)':>14} {'R²':>8} {'MAPE':>10}")
print("─" * 58)

for name, y_pred in [
    ("Linear Regression", X_test_n @ lr_w + lr_b),
    ("Neural Network", nn_predict(X_test_n, nn_params)),
]:
    print(
        f"{name:<22} {rmse(y_test, y_pred):>14.4f} {r_squared(y_test, y_pred):>8.4f} {mean_abs_pct_error(y_test, y_pred):>9.1f}%"
    )

# ── Show a sample of predictions vs actuals ───────────────────────────────────
sample = df.sample(10, random_state=7).reset_index(drop=True)
s_X = (sample[features].values - mean) / std

lr_sample_preds = s_X @ lr_w + lr_b
nn_sample_preds = nn_predict(s_X, nn_params)

for model_name, s_pred in [
    ("Linear Regression", lr_sample_preds),
    ("Neural Network", nn_sample_preds),
]:
    print(f"\n── Sample predictions ({model_name}) ──────────────────────────────")
    print(f"{'Title':<40} {'Actual $':>14} {'Predicted $':>14} {'Error':>8}")
    print("─" * 80)
    for i, row in sample.iterrows():
        actual = np.expm1(row["log_revenue"])
        predicted = np.expm1(s_pred[i])
        error_pct = (predicted - actual) / actual * 100
        title = str(row["title"])[:38]
        print(f"{title:<40} ${actual:>13,.0f} ${predicted:>13,.0f} {error_pct:>+7.1f}%")

print("──────────────────────────────")

for name, y_pred in [
    ("Linear Regression", X_test_n @ lr_w + lr_b),
    ("Neural Network", nn_predict(X_test_n, nn_params)),
]:
    errors = np.abs(np.expm1(y_pred) - np.expm1(y_test)) / np.expm1(y_test) * 100
    print(
        f"{name}: median error = {np.median(errors):.1f}%  |  % within 50% = {(errors < 50).mean() * 100:.1f}%"
    )
