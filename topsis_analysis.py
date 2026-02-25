import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# ==============================
# STEP 1: Create Decision Matrix
# ==============================

data = {
    "Model": [
        "facebook/bart-large-cnn",
        "google/pegasus-xsum",
        "t5-small",
        "google/flan-t5-small",
        "sshleifer/distilbart-cnn-12-6"
    ],
    "ROUGE-1": [44.16, 47.21, 39.20, 42.50, 43.50],
    "ROUGE-2": [21.28, 24.56, 19.55, 20.30, 20.80],
    "ROUGE-L": [40.9, 44.9, 36.8, 39.1, 39.7],
    "Inference_Time": [2.5, 3.0, 1.8, 1.9, 1.5]
}

df = pd.DataFrame(data)


# ==============================
# STEP 2: TOPSIS FUNCTION
# ==============================

def topsis(matrix_df, weights, benefit):
    matrix = matrix_df.iloc[:, 1:].values.astype(float)

    # Normalize
    norm_matrix = matrix / np.sqrt((matrix ** 2).sum(axis=0))

    # Apply weights
    weighted_matrix = norm_matrix * weights

    # Ideal best & worst
    ideal_best = np.where(benefit == 1,
                          weighted_matrix.max(axis=0),
                          weighted_matrix.min(axis=0))

    ideal_worst = np.where(benefit == 1,
                           weighted_matrix.min(axis=0),
                           weighted_matrix.max(axis=0))

    # Separation
    dist_best = np.sqrt(((weighted_matrix - ideal_best) ** 2).sum(axis=1))
    dist_worst = np.sqrt(((weighted_matrix - ideal_worst) ** 2).sum(axis=1))

    # Score
    scores = dist_worst / (dist_best + dist_worst)

    return scores


# ==============================
# STEP 3: ORIGINAL WEIGHTS
# ==============================

weights_original = np.array([0.3, 0.3, 0.2, 0.2])
benefit = np.array([1, 1, 1, 0])

df["TOPSIS_Score"] = topsis(df, weights_original, benefit)
df["Rank"] = df["TOPSIS_Score"].rank(ascending=False)

df_sorted = df.sort_values("Rank")

# Save comparison table
df_sorted.to_csv("topsis_comparison_table.csv", index=False)

print("\nOriginal Ranking:\n")
print(df_sorted)


# ==============================
# STEP 4: BAR CHART (ORIGINAL)
# ==============================

plt.figure()
plt.bar(df_sorted["Model"], df_sorted["TOPSIS_Score"])
plt.xticks(rotation=45, ha="right")
plt.title("TOPSIS Ranking - Original Weights")
plt.xlabel("Model")
plt.ylabel("TOPSIS Score")
plt.tight_layout()
plt.savefig("topsis_original_ranking.png")
plt.close()


# ==============================
# STEP 5: SENSITIVITY ANALYSIS
# ==============================

# More weight to ROUGE, less to time
weights_sensitivity = np.array([0.4, 0.3, 0.2, 0.1])

df["Sensitivity_Score"] = topsis(df.iloc[:, :5], weights_sensitivity, benefit)
df["Sensitivity_Rank"] = df["Sensitivity_Score"].rank(ascending=False)

df_sensitivity = df[["Model", "Sensitivity_Score", "Sensitivity_Rank"]]
df_sensitivity_sorted = df_sensitivity.sort_values("Sensitivity_Rank")

df_sensitivity_sorted.to_csv("topsis_sensitivity_analysis.csv", index=False)

print("\nSensitivity Analysis Ranking:\n")
print(df_sensitivity_sorted)


# ==============================
# STEP 6: BAR CHART (SENSITIVITY)
# ==============================

plt.figure()
plt.bar(df_sensitivity_sorted["Model"],
        df_sensitivity_sorted["Sensitivity_Score"])
plt.xticks(rotation=45, ha="right")
plt.title("TOPSIS Ranking - Sensitivity Analysis")
plt.xlabel("Model")
plt.ylabel("TOPSIS Score")
plt.tight_layout()
plt.savefig("topsis_sensitivity_ranking.png")
plt.close()


print("\nAll files generated successfully.")