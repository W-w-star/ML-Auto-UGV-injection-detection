import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix
)

SNR_LEVELS = [40, 35, 30, 25, 20]
K_LEVELS = [10 ** (-snr / 20) for snr in SNR_LEVELS]

N_REPEATS = 10
RANDOM_STATE = 42

LABELS = [0, 1, 2]
CLASS_NAMES = ["Auth", "PM", "VD"]

print("=" * 80)
print("RF Robustness Evaluation under Gaussian Noise")
print("=" * 80)

# Load the developed RF model, scaler and clean test dataset
rf = joblib.load("...")
scaler = joblib.load("...")
df = pd.read_csv("...")

features = list(scaler.feature_names_in_)

X_raw = df[features].astype(float)
X_array = X_raw.to_numpy()
y_true = df["label"].astype(int).to_numpy()

feature_std = np.asarray(scaler.scale_)

# Evaluation metrics
def evaluate(y_true, y_pred):

    cm = confusion_matrix(y_true, y_pred, labels=LABELS)

    metrics = {
        "VA": accuracy_score(y_true, y_pred) * 100,
        "PR": precision_score(
            y_true, y_pred, average="macro", zero_division=0
        ) * 100,
        "DR": recall_score(
            y_true, y_pred, average="macro", zero_division=0
        ) * 100,
        "FS": f1_score(
            y_true, y_pred, average="macro", zero_division=0
        ) * 100
    }

    for i, name in enumerate(CLASS_NAMES):

        TP = cm[i, i]
        FN = cm[i, :].sum() - TP
        FP = cm[:, i].sum() - TP
        TN = cm.sum() - (TP + FN + FP)

        metrics[f"DR_{name}"] = (
            TP / (TP + FN) * 100 if TP + FN else 0.0
        )

        metrics[f"MDR_{name}"] = (
            FN / (TP + FN) * 100 if TP + FN else 0.0
        )

        metrics[f"FAR_{name}"] = (
            FP / (FP + TN) * 100 if FP + TN else 0.0
        )

    return metrics

# Clean baseline evaluation
X_clean_scaled = scaler.transform(X_raw)
y_clean_pred = rf.predict(X_clean_scaled)

clean_metrics = evaluate(y_true, y_clean_pred)

all_results = [{
    "SNR": "Clean",
    "k": 0.0,
    **clean_metrics
}]

# Gaussian noise evaluation
for snr_idx, (snr, k) in enumerate(zip(SNR_LEVELS, K_LEVELS)):

    for repeat in range(N_REPEATS):

        seed = RANDOM_STATE + (snr_idx + 1) * 1000 + repeat
        rng = np.random.default_rng(seed)

        Z = rng.normal(0, 1, size=X_array.shape)

        noise = k * feature_std * Z

        X_noisy = pd.DataFrame(
            X_array + noise,
            columns=features,
            index=X_raw.index
        )

        X_noisy_scaled = scaler.transform(X_noisy)
        y_pred = rf.predict(X_noisy_scaled)

        all_results.append({
            "SNR": snr,
            "k": k,
            **evaluate(y_true, y_pred)
        })

results_df = pd.DataFrame(all_results)

# Statistical analysis
metric_columns = list(clean_metrics.keys())

summary = results_df.groupby(
    ["SNR", "k"], sort=False
)[metric_columns].agg(["mean", "std"]).fillna(0)

summary.columns = [
    f"{metric}_{stat}" for metric, stat in summary.columns
]

summary = summary.reset_index()

summary["VA_Drop_pp"] = (
    clean_metrics["VA"] - summary["VA_mean"]
)

# Academic dual-level indicator output
header_tuples = [("SNR (dB)", ""), ("k", "")]

for metric in ["VA", "PR", "DR", "FS"]:
    header_tuples.extend([
        (metric, "Mean"),
        (metric, "Std")
    ])

header_tuples.append(("VA Drop (pp)", ""))

for metric in ["DR", "MDR", "FAR"]:
    for cls in CLASS_NAMES:
        header_tuples.append(
            (f"Class-specific {metric} (%)", cls)
        )

table_rows = []

for _, row in summary.iterrows():

    row_data = [row["SNR"], row["k"]]

    for metric in ["VA", "PR", "DR", "FS"]:
        row_data.extend([
            row[f"{metric}_mean"],
            row[f"{metric}_std"]
        ])

    row_data.append(row["VA_Drop_pp"])

    for metric in ["DR", "MDR", "FAR"]:
        for cls in CLASS_NAMES:
            row_data.append(row[f"{metric}_{cls}_mean"])

    table_rows.append(row_data)

multi_columns = pd.MultiIndex.from_tuples(header_tuples)
df_results = pd.DataFrame(table_rows, columns=multi_columns)

# Table (a): Overall classification performance
cols_part1 = [
    col for col in df_results.columns
    if "Class-specific" not in col[0]
]

df_part1 = df_results[cols_part1]

print("\n>>> Table (a): Overall Classification Performance")
print("-" * 100)
print(df_part1.to_string(
    index=False, float_format="%.2f",
    formatters={("k", ""): "{:.4f}".format}
))
print("-" * 100)

# Table (b): Class-specific detection performance
cols_part2 = [("SNR (dB)", ""), ("k", "")] + [
    col for col in df_results.columns
    if "Class-specific" in col[0]
]

df_part2 = df_results[cols_part2]

print("\n>>> Table (b): Class-specific Detection Performance")
print("-" * 100)
print(df_part2.to_string(
    index=False, float_format="%.2f",
    formatters={("k", ""): "{:.4f}".format}
))
print("-" * 100)
