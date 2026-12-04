"""
Football IQ: What Statistics Actually Predict Winning in the Premier League
===========================================================================
Author : Advait Khemka
Dataset: EPL 2023-24 Season (380 matches, 20 teams)

What this project answers:
  1. Which stats separate winners from losers?
  2. Does home advantage still matter?
  3. What do the Top 6 do differently?
  4. Can we predict match outcomes from pre-match statistics?
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings("ignore")

# -- Styling ------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.dpi": 150,
})
PALETTE   = ["#1a237e", "#e53935", "#43a047", "#fb8c00", "#8e24aa"]
BLUE      = "#1a237e"
RED       = "#e53935"
GREEN     = "#43a047"
GOLD      = "#f9a825"
LIGHT_BG  = "#f5f5f5"

# -- Load data ----------------------------------------------------------------
df = pd.read_csv("data/epl_2324.csv")
print(f"Loaded {len(df)} matches | {df['HomeTeam'].nunique()} teams")

# -- 1. Build season standings ------------------------------------------------
def build_standings(df):
    records = {}
    for _, row in df.iterrows():
        for side, team, goals_f, goals_a, result_win, result_loss in [
            ("H", row.HomeTeam, row.FTHG, row.FTAG, "H", "A"),
            ("A", row.AwayTeam, row.FTAG, row.FTHG, "A", "H"),
        ]:
            if team not in records:
                records[team] = dict(P=0, W=0, D=0, L=0, GF=0, GA=0, Pts=0,
                                     Shots=0, ShotsOT=0, Corners=0, Fouls=0)
            r = records[team]
            r["P"]  += 1
            r["GF"] += goals_f
            r["GA"] += goals_a
            r["Shots"]    += row.HS if side == "H" else row.AS
            r["ShotsOT"]  += row.HST if side == "H" else row.AST
            r["Corners"]  += row.HC if side == "H" else row.AC
            r["Fouls"]    += row.HF if side == "H" else row.AF
            if row.FTR == result_win:
                r["W"] += 1; r["Pts"] += 3
            elif row.FTR == "D":
                r["D"] += 1; r["Pts"] += 1
            else:
                r["L"] += 1
    st = pd.DataFrame(records).T.sort_values("Pts", ascending=False)
    st["GD"]           = st["GF"] - st["GA"]
    st["ShotAccuracy"] = (st["ShotsOT"] / st["Shots"] * 100).round(1)
    st["GoalsPerShot"] = (st["GF"] / st["Shots"]).round(3)
    st["Rank"]         = range(1, len(st) + 1)
    return st

standings = build_standings(df)
print(standings[["Rank","P","W","D","L","GF","GA","GD","Pts"]].to_string())


# ============================================================
# CHART 1 - Final League Table
# ============================================================
fig, ax = plt.subplots(figsize=(12, 7))
colors = [GREEN if i < 4 else (BLUE if i < 6 else (GOLD if i > 16 else "#90a4ae"))
          for i in range(len(standings))]
bars = ax.barh(standings.index[::-1], standings["Pts"][::-1], color=colors[::-1],
               edgecolor="white", linewidth=0.5)
ax.set_xlabel("Points", fontsize=12)
ax.set_title("EPL 2023-24 Final Standings", fontsize=15, fontweight="bold", pad=15)
ax.set_facecolor(LIGHT_BG)
fig.patch.set_facecolor(LIGHT_BG)
for bar, pts in zip(bars, standings["Pts"][::-1]):
    ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
            str(int(pts)), va="center", fontsize=9)
patches = [mpatches.Patch(color=GREEN, label="Champions League (Top 4)"),
           mpatches.Patch(color=BLUE,  label="Europa League (5-6)"),
           mpatches.Patch(color=GOLD,  label="Relegated (Bottom 3)")]
ax.legend(handles=patches, loc="lower right", fontsize=9)
plt.tight_layout()
plt.savefig("images/01_standings.png", bbox_inches="tight")
plt.close()
print("Chart 1 saved")


# ============================================================
# CHART 2 - Home Advantage Analysis
# ============================================================
result_counts = df["FTR"].value_counts()
home_pct = result_counts["H"] / len(df) * 100
draw_pct = result_counts["D"] / len(df) * 100
away_pct = result_counts["A"] / len(df) * 100
home_goals = df["FTHG"].mean()
away_goals = df["FTAG"].mean()
home_shots = df["HS"].mean()
away_shots = df["AS"].mean()
home_sot   = df["HST"].mean()
away_sot   = df["AST"].mean()

fig, axes = plt.subplots(1, 3, figsize=(14, 5))
fig.suptitle("Home Advantage: Does It Still Matter?", fontsize=14, fontweight="bold")
fig.patch.set_facecolor(LIGHT_BG)
wedges, texts, autotexts = axes[0].pie(
    [home_pct, draw_pct, away_pct],
    labels=["Home Win", "Draw", "Away Win"],
    autopct="%1.1f%%",
    colors=[BLUE, "#90a4ae", RED],
    startangle=90,
    wedgeprops={"edgecolor": "white", "linewidth": 2}
)
for t in autotexts: t.set_fontsize(11)
axes[0].set_title("Match Outcomes", fontweight="bold")
categories = ["Avg Goals", "Avg Shots", "Avg Shots on Target"]
home_vals  = [home_goals, home_shots, home_sot]
away_vals  = [away_goals, away_shots, away_sot]
x = np.arange(len(categories))
w = 0.35
axes[1].bar(x - w/2, home_vals, w, label="Home", color=BLUE, alpha=0.85)
axes[1].bar(x + w/2, away_vals, w, label="Away", color=RED,  alpha=0.85)
axes[1].set_xticks(x); axes[1].set_xticklabels(categories, fontsize=9)
axes[1].legend(); axes[1].set_title("Home vs Away Stats", fontweight="bold")
axes[1].set_facecolor(LIGHT_BG)
team_home_wins, team_total = {}, {}
for _, r in df.iterrows():
    team_total[r.HomeTeam] = team_total.get(r.HomeTeam, 0) + 1
    if r.FTR == "H":
        team_home_wins[r.HomeTeam] = team_home_wins.get(r.HomeTeam, 0) + 1
home_wr = {t: team_home_wins.get(t, 0)/team_total.get(t, 1)*100 for t in standings.index[:10]}
hw_series = pd.Series(home_wr).sort_values(ascending=True)
axes[2].barh(hw_series.index, hw_series.values, color=BLUE, alpha=0.8)
axes[2].set_xlabel("Home Win %"); axes[2].set_title("Home Win Rate - Top 10 Teams", fontweight="bold")
axes[2].set_facecolor(LIGHT_BG)
plt.tight_layout()
plt.savefig("images/02_home_advantage.png", bbox_inches="tight")
plt.close()
print("Chart 2 saved")


# ============================================================
# CHART 3 - Key Stats vs Points
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("What Separates Winners from Losers?", fontsize=14, fontweight="bold")
fig.patch.set_facecolor(LIGHT_BG)
x_sot = standings["ShotsOT"]
y_pts = standings["Pts"]
scatter = axes[0].scatter(x_sot, y_pts, c=y_pts, cmap="RdYlGn", s=120,
                           edgecolors="grey", linewidth=0.5, zorder=3)
for team in standings.index:
    axes[0].annotate(team, (standings.loc[team, "ShotsOT"], standings.loc[team, "Pts"]),
                     textcoords="offset points", xytext=(4, 4), fontsize=7)
m, b = np.polyfit(x_sot, y_pts, 1)
xr = np.linspace(x_sot.min(), x_sot.max(), 100)
axes[0].plot(xr, m*xr+b, "--", color=BLUE, alpha=0.6, linewidth=1.5)
axes[0].set_xlabel("Total Shots on Target", fontsize=11)
axes[0].set_ylabel("Points", fontsize=11)
axes[0].set_title("Shots on Target -> Points", fontweight="bold")
axes[0].set_facecolor(LIGHT_BG)
corr = x_sot.corr(y_pts)
axes[0].text(0.05, 0.95, f"r = {corr:.2f}", transform=axes[0].transAxes, fontsize=10, va="top",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
stat_map = {
    "Shots on Target": standings["ShotsOT"].corr(standings["Pts"]),
    "Goals Scored":    standings["GF"].corr(standings["Pts"]),
    "Goal Difference": standings["GD"].corr(standings["Pts"]),
    "Total Shots":     standings["Shots"].corr(standings["Pts"]),
    "Corners":         standings["Corners"].corr(standings["Pts"]),
    "Fouls":           standings["Fouls"].corr(standings["Pts"]),
    "Goals Conceded":  standings["GA"].corr(standings["Pts"]),
}
corr_series = pd.Series(stat_map).sort_values()
bar_colors  = [RED if v < 0 else GREEN for v in corr_series.values]
axes[1].barh(corr_series.index, corr_series.values, color=bar_colors, alpha=0.85, edgecolor="white")
axes[1].axvline(0, color="black", linewidth=0.8)
axes[1].set_xlabel("Correlation with Final Points (r)", fontsize=11)
axes[1].set_title("Stat Correlations with Winning", fontweight="bold")
axes[1].set_facecolor(LIGHT_BG)
plt.tight_layout()
plt.savefig("images/03_key_stats.png", bbox_inches="tight")
plt.close()
print("Chart 3 saved")


# ============================================================
# CHART 4 - Top 6 vs Rest
# ============================================================
top6 = list(standings.index[:6])
rest = list(standings.index[6:])
def group_avg(teams_list, stat):
    return standings.loc[teams_list, stat].mean()
metrics = ["Goals Scored", "Shots on Target", "Shot Accuracy (%)", "Corners", "Goals Conceded"]
top6_data = [group_avg(top6, c) for c in ["GF","ShotsOT","ShotAccuracy","Corners","GA"]]
rest_data = [group_avg(rest, c) for c in ["GF","ShotsOT","ShotAccuracy","Corners","GA"]]
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Top 6 vs The Rest", fontsize=14, fontweight="bold")
fig.patch.set_facecolor(LIGHT_BG)
x = np.arange(len(metrics))
w = 0.35
axes[0].bar(x - w/2, top6_data, w, label="Top 6", color=BLUE, alpha=0.85)
axes[0].bar(x + w/2, rest_data, w, label="Rest",  color=RED,  alpha=0.85)
axes[0].set_xticks(x)
axes[0].set_xticklabels(metrics, fontsize=9, rotation=15, ha="right")
axes[0].legend(fontsize=10)
axes[0].set_title("Average per Team - Top 6 vs Rest", fontweight="bold")
axes[0].set_facecolor(LIGHT_BG)
wdl = []
for team in standings.index:
    w_pct = standings.loc[team, "W"] / standings.loc[team, "P"] * 100
    d_pct = standings.loc[team, "D"] / standings.loc[team, "P"] * 100
    l_pct = standings.loc[team, "L"] / standings.loc[team, "P"] * 100
    wdl.append([w_pct, d_pct, l_pct])
wdl_df = pd.DataFrame(wdl, index=standings.index, columns=["Win%", "Draw%", "Loss%"])
wdl_df_plot = wdl_df.sort_values("Win%", ascending=True)
ax = axes[1]
ax.barh(wdl_df_plot.index, wdl_df_plot["Win%"],  color=GREEN, label="Win%",  alpha=0.85)
ax.barh(wdl_df_plot.index, wdl_df_plot["Draw%"], left=wdl_df_plot["Win%"],
        color=GOLD, label="Draw%", alpha=0.85)
ax.barh(wdl_df_plot.index, wdl_df_plot["Loss%"],
        left=wdl_df_plot["Win%"] + wdl_df_plot["Draw%"],
        color=RED, label="Loss%", alpha=0.85)
ax.set_xlabel("Percentage of Matches (%)")
ax.set_title("Win / Draw / Loss Breakdown", fontweight="bold")
ax.legend(loc="lower right", fontsize=9)
ax.set_facecolor(LIGHT_BG)
ax.axvline(50, color="black", linewidth=0.6, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig("images/04_top6_vs_rest.png", bbox_inches="tight")
plt.close()
print("Chart 4 saved")


# ============================================================
# CHART 5 - Machine Learning
# ============================================================
features = ["HS", "AS", "HST", "AST", "HC", "AC", "HF", "AF"]
X = df[features]
y = df["FTR"]
le = LabelEncoder()
y_enc = le.fit_transform(y)
X_train, X_test, y_train, y_test = train_test_split(
    X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
)
model = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"Model accuracy: {acc:.1%}")
print(classification_report(y_test, y_pred, target_names=le.classes_))
feat_imp = pd.Series(model.feature_importances_, index=features).sort_values()
feat_labels = {
    "HS": "Home Shots", "AS": "Away Shots",
    "HST": "Home Shots on Target", "AST": "Away Shots on Target",
    "HC": "Home Corners", "AC": "Away Corners",
    "HF": "Home Fouls", "AF": "Away Fouls"
}
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Machine Learning: Predicting Match Outcomes", fontsize=14, fontweight="bold")
fig.patch.set_facecolor(LIGHT_BG)
imp_labels = [feat_labels[f] for f in feat_imp.index]
bar_c = [BLUE if "Home" in feat_labels[f] else RED for f in feat_imp.index]
axes[0].barh(imp_labels, feat_imp.values, color=bar_c, alpha=0.85)
axes[0].set_xlabel("Feature Importance Score")
axes[0].set_title("What Features Does the Model Rely On?", fontweight="bold")
axes[0].set_facecolor(LIGHT_BG)
blue_p = mpatches.Patch(color=BLUE, label="Home Team Stat")
red_p  = mpatches.Patch(color=RED,  label="Away Team Stat")
axes[0].legend(handles=[blue_p, red_p])
cm_matrix = confusion_matrix(y_test, y_pred)
sns.heatmap(cm_matrix, annot=True, fmt="d", cmap="Blues",
            xticklabels=le.classes_, yticklabels=le.classes_,
            ax=axes[1], linewidths=0.5)
axes[1].set_xlabel("Predicted", fontsize=11)
axes[1].set_ylabel("Actual", fontsize=11)
axes[1].set_title(f"Confusion Matrix (Accuracy: {acc:.1%})", fontweight="bold")
plt.tight_layout()
plt.savefig("images/05_ml_model.png", bbox_inches="tight")
plt.close()
print("Chart 5 saved")
print("All 5 charts generated!")
