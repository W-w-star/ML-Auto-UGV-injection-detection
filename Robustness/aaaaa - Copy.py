import numpy as np
import pandas as pd

TARGET_MODEL = "Noise-augmented RF"
SNR_ORDER = ["Clean", "36", "32", "28", "24", "18"]

df = test_results[
    test_results["Model"] == TARGET_MODEL
].copy()

CLASS_NAMES = ["Auth", "PM", "VD"]

clean_VA = df.loc[df["SNR"] == "Clean", "VA"].mean()

metric_map = {
    "VA": "VA",
    "PR": "PR_macro",
    "DR": "DR_macro",
    "FS": "FS"
}

# Statistical analysis
table_rows = []

for snr in SNR_ORDER:

    subset = df[df["SNR"] == snr]

    k = 0.0 if snr == "Clean" else 10 ** (-float(snr) / 20)

    row_data = [snr, k]

    for metric in metric_map.values():

        mean = subset[metric].mean()
        std = subset[metric].std(ddof=1) if len(subset) > 1 else 0.0

        row_data.extend([mean, std])

    row_data.append(clean_VA - subset["VA"].mean())

    for metric in ["DR", "MDR", "FAR"]:
        for cls in CLASS_NAMES:
            row_data.append(subset[f"{metric}_{cls}"].mean())

    table_rows.append(row_data)

# Academic dual-level indicator output
header_tuples = [("SNR (dB)", ""), ("k", "")]

for metric in metric_map:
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

multi_columns = pd.MultiIndex.from_tuples(header_tuples)
df_results = pd.DataFrame(table_rows, columns=multi_columns)

# Table 8: Overall classification performance
cols_part1 = [
    col for col in df_results.columns
    if "Class-specific" not in col[0]
]

table8 = df_results[cols_part1]

print("\n>>> Table 8: Overall Classification Performance")
print("-" * 100)
print(table8.to_string(
    index=False, float_format="%.2f",
    formatters={("k", ""): "{:.4f}".format}
))
print("-" * 100)

# Table 9: Class-specific detection performance
cols_part2 = [("SNR (dB)", ""), ("k", "")] + [
    col for col in df_results.columns
    if "Class-specific" in col[0]
]

table9 = df_results[cols_part2]

print("\n>>> Table 9: Class-specific Detection Performance")
print("-" * 100)
print(table9.to_string(
    index=False, float_format="%.2f",
    formatters={("k", ""): "{:.4f}".format}
))
print("-" * 100)