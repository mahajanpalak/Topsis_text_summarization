import numpy as np
import pandas as pd

# =====================================
# Pretrained Models from Hugging Face
# (Performance values from model cards)
# =====================================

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
    "ROUGE-L": [40.90, 44.90, 36.80, 39.10, 39.70],
    "Inference_Time": [2.5, 3.0, 1.8, 1.9, 1.5]
}

df = pd.DataFrame(data)

print("\nOriginal Decision Matrix:\n")
print(df)

# =====================================
# Apply TOPSIS
# =====================================

criteria = df[
    ["ROUGE-1", "ROUGE-2", "ROUGE-L", "Inference_Time"]
].values.astype(float)

# Step 1: Vector Normalization
norm = criteria / np.sqrt((criteria ** 2).sum(axis=0))

# Step 2: Weights (can be adjusted)
weights = np.array([0.3, 0.25, 0.25, 0.2])
weighted = norm * weights

# Step 3: Ideal Best and Worst
ideal_best = np.array([
    weighted[:, 0].max(),
    weighted[:, 1].max(),
    weighted[:, 2].max(),
    weighted[:, 3].min()   # time is cost
])

ideal_worst = np.array([
    weighted[:, 0].min(),
    weighted[:, 1].min(),
    weighted[:, 2].min(),
    weighted[:, 3].max()
])

# Step 4: Distance Calculation
dist_best = np.sqrt(((weighted - ideal_best) ** 2).sum(axis=1))
dist_worst = np.sqrt(((weighted - ideal_worst) ** 2).sum(axis=1))

# Step 5: TOPSIS Score
topsis_score = dist_worst / (dist_best + dist_worst)

df["TOPSIS_Score"] = topsis_score
df["Rank"] = df["TOPSIS_Score"].rank(ascending=False)

df = df.sort_values(by="TOPSIS_Score", ascending=False)

print("\nTOPSIS Ranking:\n")
print(df)

df.to_csv("topsis_results.csv", index=False)

print("\nResults saved to topsis_results.csv")