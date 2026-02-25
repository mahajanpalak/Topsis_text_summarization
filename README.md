# TOPSIS-Based Evaluation of Pretrained Text Summarization Models

## 📌 Project Overview

This project applies the **TOPSIS (Technique for Order Preference by Similarity to Ideal Solution)** multi-criteria decision-making method to evaluate and rank pretrained text summarization models available on Hugging Face.

The objective is to determine the best model based on a trade-off between:

- ROUGE-1 (Quality)
- ROUGE-2 (Quality)
- ROUGE-L (Quality)
- Inference Time (Efficiency)

---

## 📁 Project Structure

```
topsis_analysis.py
topsis_summarization.py
topsis_comparison_table.csv
topsis_results.csv
topsis_original_ranking.png
topsis_sensitivity_analysis.csv
topsis_sensitivity_ranking.png
README.md
```

---

## ⚙️ Methodology

### Step 1 — Decision Matrix Construction

Five pretrained summarization models were evaluated:

- facebook/bart-large-cnn  
- google/pegasus-xsum  
- t5-small  
- google/flan-t5-small  
- sshleifer/distilbart-cnn-12-6  

### Criteria Used

- ROUGE-1 → Benefit  
- ROUGE-2 → Benefit  
- ROUGE-L → Benefit  
- Inference Time → Cost  

---

### Step 2 — TOPSIS Implementation

The following steps were performed:

1. Normalize the decision matrix  
2. Apply criteria weights  
3. Determine ideal best and ideal worst solutions  
4. Compute Euclidean distance from ideal solutions  
5. Calculate TOPSIS score  
6. Rank models  

---

# 📊 Results

## 🔹 Original Ranking (Balanced Weights)

Weights:
- ROUGE-1 = 0.3  
- ROUGE-2 = 0.3  
- ROUGE-L = 0.2  
- Inference Time = 0.2  

🥇 **Best Model:** sshleifer/distilbart-cnn-12-6  

### 📈 Visualization

![Original Ranking](screenshots/original.png)

---

## 🔎 Sensitivity Analysis (Quality-Focused Weights)

Modified Weights:
- ROUGE-1 = 0.4  
- ROUGE-2 = 0.3  
- ROUGE-L = 0.2  
- Inference Time = 0.1  

🥇 **Best Model:** google/pegasus-xsum  

### 📈 Visualization

![Sensitivity Ranking](screenshots/sensitivity.png)

---

## 📋 Original Ranking Table

![Original Table](screenshots/org_table.png)


## 📋 Sensitivity Ranking Table

![Sensitivity Table](screenshots/sens_table.png)

---

# 📌 Key Difference Between Rankings

| Scenario | Rank 1 Model | Reason |
|-----------|-------------|--------|
| Original Weights | DistilBART | Best balance between quality and speed |
| Sensitivity Analysis | Pegasus | Highest ROUGE performance when quality is prioritized |

### Interpretation

- When inference time matters → **DistilBART** is optimal.
- When quality is priority → **Pegasus** is optimal.

This demonstrates that model selection depends on deployment requirements.

---

# 🚀 How to Run

Install dependencies:

```
pip install pandas numpy matplotlib
```

Run:

```
python topsis_analysis.py
```

Outputs (CSV + PNG files) will be generated automatically.

---

# 🎓 Academic Contribution

This project demonstrates:

- Application of Multi-Criteria Decision Making (MCDM)
- Practical implementation of TOPSIS
- AI model selection using quantitative evaluation
- Sensitivity analysis for robustness validation

---

# ✅ Conclusion

TOPSIS provides a systematic and objective framework for selecting pretrained summarization models based on performance-efficiency trade-offs.

The best model depends on whether the system prioritizes quality or computational efficiency.
