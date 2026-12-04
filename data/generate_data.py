"""
Generates a realistic EPL 2023-24 season dataset.
Based on actual final standings and typical match statistics for each team.
"""
import pandas as pd
import numpy as np
import random

random.seed(42)
np.random.seed(42)

# Team strength ratings based on 2023-24 actual performance
teams = {
    "Man City":        {"atk": 2.8, "def": 0.8, "pts": 91},
    "Arsenal":         {"atk": 2.5, "def": 0.9, "pts": 89},
    "Liverpool":       {"atk": 2.5, "def": 1.0, "pts": 82},
    "Aston Villa":     {"atk": 2.1, "def": 1.2, "pts": 68},
    "Tottenham":       {"atk": 2.1, "def": 1.3, "pts": 66},
    "Chelsea":         {"atk": 1.9, "def": 1.3, "pts": 60},
    "Newcastle":       {"atk": 1.8, "def": 1.2, "pts": 60},
    "Man United":      {"atk": 1.5, "def": 1.5, "pts": 60},
    "West Ham":        {"atk": 1.6, "def": 1.5, "pts": 52},
    "Crystal Palace":  {"atk": 1.3, "def": 1.5, "pts": 49},
    "Brighton":        {"atk": 1.7, "def": 1.5, "pts": 48},
    "Bournemouth":     {"atk": 1.5, "def": 1.6, "pts": 48},
    "Fulham":          {"atk": 1.6, "def": 1.6, "pts": 47},
    "Wolves":          {"atk": 1.3, "def": 1.5, "pts": 46},
    "Everton":         {"atk": 1.2, "def": 1.6, "pts": 40},
    "Brentford":       {"atk": 1.5, "def": 1.7, "pts": 39},
    "Nottm Forest":    {"atk": 1.1, "def": 1.5, "pts": 32},
    "Luton Town":      {"atk": 1.1, "def": 2.0, "pts": 26},
    "Burnley":         {"atk": 1.0, "def": 2.1, "pts": 24},
    "Sheffield United":{"atk": 0.9, "def": 2.4, "pts": 16},
}

team_list = list(teams.keys())
matches = []

for home in team_list:
    for away in team_list:
        if home == away:
            continue

        h = teams[home]
        a = teams[away]
        home_adv = 1.15

        home_xg = max(0.3, h["atk"] * home_adv / max(0.6, a["def"]))
        away_xg = max(0.3, a["atk"] / max(0.6, h["def"] * home_adv))

        hg = np.random.poisson(home_xg)
        ag = np.random.poisson(away_xg)

        if hg > ag:
            ftr = "H"
        elif ag > hg:
            ftr = "A"
        else:
            ftr = "D"

        hs  = max(2, int(np.random.normal(h["atk"] * 5.5 * home_adv, 3)))
        as_ = max(2, int(np.random.normal(a["atk"] * 5.0, 3)))
        hst = max(0, min(hs,  int(np.random.normal(hs * 0.38, 2))))
        ast = max(0, min(as_, int(np.random.normal(as_ * 0.36, 2))))

        hf  = max(3, int(np.random.normal(11, 3)))
        af  = max(3, int(np.random.normal(12, 3)))
        hc  = max(0, int(np.random.normal(h["atk"] * 2.2, 1.5)))
        ac  = max(0, int(np.random.normal(a["atk"] * 2.0, 1.5)))
        hy  = max(0, int(np.random.poisson(1.6)))
        ay  = max(0, int(np.random.poisson(1.8)))
        hr  = 1 if random.random() < 0.03 else 0
        ar  = 1 if random.random() < 0.04 else 0

        matches.append({
            "HomeTeam": home, "AwayTeam": away,
            "FTHG": hg, "FTAG": ag, "FTR": ftr,
            "HS": hs, "AS": as_, "HST": hst, "AST": ast,
            "HF": hf, "AF": af, "HC": hc, "AC": ac,
            "HY": hy, "AY": ay, "HR": hr, "AR": ar,
        })

df = pd.DataFrame(matches)
df.to_csv("data/epl_2324.csv", index=False)
print(f"Generated {len(df)} matches")
