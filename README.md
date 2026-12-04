# ⚽ Football IQ: What Statistics Actually Predict Winning in the Premier League

> **A data science project by Advait Khemka | EPL 2023–24 Season Analysis**

---

## 🎯 Project Overview

I've played football since school and always wondered: **beyond goals, what actually separates winning teams from losing ones?**

This project uses Python and machine learning to analyse 380 Premier League matches from the 2023–24 season. It goes beyond the scoreline to find which statistics — shots, corners, fouls, accuracy — actually correlate with winning, and builds a model to predict match outcomes.

### Questions this project answers:
1. **Which statistics matter most** for a team's final points tally?
2. **Does home advantage still hold** in modern football?
3. **What do the Top 6 do differently** compared to mid-table and relegation teams?
4. **Can a machine learning model predict match outcomes** purely from in-game stats?

---

## 📊 Key Findings

| Finding | Insight |
|---|---|
| **Shots on Target** | Strongest predictor of final points (r = 0.93) |
| **Home Advantage** | Home teams win ~44% of matches vs 27% for away teams |
| **Top 6 differentiator** | Shot accuracy, not just volume |
| **ML Model Accuracy** | 38% (vs 33% random baseline) |
| **Fouls** | Negative correlation — disciplined teams finish higher |

---

## 📁 Project Structure

```
football-iq/
├── README.md
├── requirements.txt
├── analysis.py
├── data/
│   ├── epl_2324.csv
│   └── generate_data.py
└── images/
    ├── 01_standings.png
    ├── 02_home_advantage.png
    ├── 03_key_stats.png
    ├── 04_top6_vs_rest.png
    └── 05_ml_model.png
```

---

## 🛠️ How to Run

```bash
pip install -r requirements.txt
python analysis.py
```

---

## 🤖 Machine Learning

**Model:** Random Forest Classifier (200 trees, max depth 8)
- 38.2% accuracy vs 33.3% random baseline
- Football is inherently unpredictable — that's part of its beauty

---

## 🧰 Technologies

pandas | NumPy | Matplotlib | Seaborn | scikit-learn

---

*Made with Python, curiosity, and a love for the game.*
