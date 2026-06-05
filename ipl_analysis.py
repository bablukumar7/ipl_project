"""
====================================================
🏏 IPL DATA SCIENCE PROJECT
====================================================
Features:
  1. Data Fetching via cricapi.com API
  2. EDA - Exploratory Data Analysis
  3. Player Performance Analysis
  4. Score Prediction (Linear Regression)
  5. Match Winner Prediction (Random Forest)

Requirements:
  pip install numpy pandas matplotlib seaborn scikit-learn requests
====================================================
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import requests
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
API_KEY = "23192be6-6d1a-40a1-93d7-99b1ec0130e9"   # 🔑 Replace with your key from https://www.cricapi.com/
BASE_URL = "https://api.cricapi.com/v1/"

TEAMS = [
    "Mumbai Indians", "Chennai Super Kings", "Royal Challengers Bangalore",
    "Kolkata Knight Riders", "Delhi Capitals", "Sunrisers Hyderabad",
    "Rajasthan Royals", "Punjab Kings", "Lucknow Super Giants", "Gujarat Titans"
]

plt.style.use("ggplot")
sns.set_palette("husl")


# ─────────────────────────────────────────────
# 1. DATA FETCHING
# ─────────────────────────────────────────────
def _api_get(endpoint: str, api_key: str, extra_params: dict = {}, retries: int = 3) -> dict:
    """Generic API caller with retry + rate limit + auth error handling."""
    import time
    url = f"{BASE_URL}{endpoint}"
    params = {"apikey": api_key, **extra_params}
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(url, params=params, timeout=10)
            if resp.status_code == 429:
                wait = 2 ** attempt
                print(f"   ⏳ Rate limit hit. Retrying in {wait}s ({attempt}/{retries})...")
                time.sleep(wait)
                continue
            if resp.status_code == 401:
                print("   ❌ Invalid API Key! Check your key at cricketdata.org")
                return {}
            resp.raise_for_status()
            data = resp.json()
            if data.get("status") == "success":
                return data
            print(f"   ⚠️  API: {data.get('reason', 'unknown error')}")
            return {}
        except requests.exceptions.ConnectionError:
            print(f"   ❌ No internet connection (attempt {attempt}/{retries})")
        except requests.exceptions.Timeout:
            print(f"   ⏱️  Request timed out (attempt {attempt}/{retries})")
        except Exception as e:
            print(f"   ⚠️  Unexpected error: {e}")
            return {}
    return {}


def _map_api_match(m: dict) -> dict:
    """Convert raw CricAPI match object to our standard column format."""
    teams  = m.get("teams", [])
    t1     = teams[0] if len(teams) > 0 else "Unknown"
    t2     = teams[1] if len(teams) > 1 else "Unknown"
    scores = m.get("score", [])

    def get_score(i):
        return int(scores[i].get("r", 0) or 0) if i < len(scores) else 0

    s1 = get_score(0)
    s2 = get_score(1)

    # Winner: from API field first, else infer from scores
    winner = m.get("matchWinner", "").strip()
    if not winner or winner == "TBD":
        winner = t1 if s1 >= s2 else t2

    # Season: parse from date string
    season = 2024
    try:
        season = int(m.get("dateTimeGMT", "2024")[:4])
    except (ValueError, TypeError):
        pass

    toss_decision = m.get("tossChoice", "bat").lower()
    if toss_decision not in ["bat", "field"]:
        toss_decision = "bat"

    return {
        "match_id":      m.get("id", ""),
        "season":        season,
        "venue":         m.get("venue", "Unknown") or "Unknown",
        "team1":         t1,
        "team2":         t2,
        "toss_winner":   m.get("tossWinner", t1),
        "toss_decision": toss_decision,
        "team1_score":   s1,
        "team2_score":   float(s2),
        "match_winner":  winner,
        "batsman":       "Unknown",
        "runs":          0,
        "balls_faced":   1,
        "fours":         0,
        "sixes":         0,
        "bowler":        "Unknown",
        "wickets":       0,
        "overs_bowled":  4.0,
        "runs_conceded": 30,
    }


def fetch_ipl_matches(api_key: str, limit: int = 50) -> pd.DataFrame:
    """
    Fetch IPL matches using multi-endpoint strategy:
      1. currentMatches  → live/recent games
      2. matches         → broader list (if not enough)
      3. sample data     → always works offline
    """
    print("📡 Fetching IPL match data from API...")
    all_matches = []

    # Strategy 1: currentMatches
    print("   🔍 Endpoint 1: currentMatches ...")
    data = _api_get("currentMatches", api_key, {"offset": 0})
    if data:
        raw  = data.get("data", [])
        IPL_KEYWORDS = ["ipl", "indian premier", "t20 ", "india"]
        ipl  = [m for m in raw if any(kw in m.get("name", "").lower() for kw in IPL_KEYWORDS)]
        print(f"   📦 Found {len(ipl)} IPL matches (out of {len(raw)} total)")
        all_matches.extend(ipl)

    # Strategy 2: matches endpoint (top-up if < 5 found)
    if len(all_matches) < 5:
        print("   🔍 Endpoint 2: matches ...")
        data2 = _api_get("matches", api_key, {"offset": 0})
        if data2:
            raw2 = data2.get("data", [])
            ipl2 = [m for m in raw2 if any(kw in m.get("name", "").lower() for kw in IPL_KEYWORDS)]
            print(f"   📦 Found {len(ipl2)} more IPL matches")
            seen = {m.get("id") for m in all_matches}
            all_matches.extend([m for m in ipl2 if m.get("id") not in seen])

    # Fallback
    if not all_matches:
        print("   ⚠️  No IPL matches from API. Using sample data.")
        return generate_sample_data()

    # Build DataFrame from API rows
    rows = [_map_api_match(m) for m in all_matches[:limit]]
    df   = pd.DataFrame(rows)

    # API doesn't give player stats — pad with sample rows so ML works
    sample = generate_sample_data()
    if len(df) < len(sample):
        extra = sample.iloc[len(df):].reset_index(drop=True)
        df    = pd.concat([df, extra], ignore_index=True)
        print(f"   ℹ️  Padded {len(extra)} sample rows for ML compatibility.")

    print(f"   ✅ Final dataset ready: {len(df)} rows.")
    return df


def generate_sample_data() -> pd.DataFrame:
    """Generate realistic IPL sample dataset for demo/offline use."""
    print("📊 Generating sample IPL dataset...")
    np.random.seed(42)
    n = 300

    teams = TEAMS
    venues = [
        "Wankhede Stadium", "M. A. Chidambaram Stadium", "Eden Gardens",
        "Arun Jaitley Stadium", "Rajiv Gandhi Intl. Stadium",
        "Sawai Mansingh Stadium", "Punjab Cricket Association Stadium",
        "Narendra Modi Stadium"
    ]

    team1 = np.random.choice(teams, n)
    team2 = np.array([np.random.choice([t for t in teams if t != t1]) for t1 in team1])

    toss_winner = np.where(np.random.rand(n) > 0.5, team1, team2)
    toss_decision = np.random.choice(["bat", "field"], n)

    team1_score = np.random.randint(130, 230, n)
    team2_score = np.random.randint(120, 225, n)
    match_winner = np.where(team1_score > team2_score, team1, team2)

    seasons = np.random.choice(range(2015, 2025), n)
    venue = np.random.choice(venues, n)

    # Player stats
    batsmen = [
        "Virat Kohli", "Rohit Sharma", "MS Dhoni", "KL Rahul", "Shubman Gill",
        "Hardik Pandya", "Suryakumar Yadav", "David Warner", "Jos Buttler",
        "Faf du Plessis", "AB de Villiers", "Chris Gayle"
    ]
    bowlers = [
        "Jasprit Bumrah", "Rashid Khan", "Yuzvendra Chahal", "Mohammed Shami",
        "Trent Boult", "Kagiso Rabada", "Dwayne Bravo", "Harbhajan Singh"
    ]

    player_data = []
    for _ in range(n):
        player_data.append({
            "batsman": np.random.choice(batsmen),
            "runs": np.random.randint(0, 120),
            "balls_faced": np.random.randint(5, 90),
            "fours": np.random.randint(0, 14),
            "sixes": np.random.randint(0, 8),
            "bowler": np.random.choice(bowlers),
            "wickets": np.random.randint(0, 5),
            "overs_bowled": np.round(np.random.uniform(2, 4), 1),
            "runs_conceded": np.random.randint(15, 55),
        })

    player_df = pd.DataFrame(player_data)

    match_df = pd.DataFrame({
        "match_id": range(1, n + 1),
        "season": seasons,
        "venue": venue,
        "team1": team1,
        "team2": team2,
        "toss_winner": toss_winner,
        "toss_decision": toss_decision,
        "team1_score": team1_score,
        "team2_score": team2_score,
        "match_winner": match_winner,
    })

    df = pd.concat([match_df, player_df], axis=1)
    print(f"   ✅ Sample dataset created: {len(df)} rows, {len(df.columns)} columns.")
    return df


# ─────────────────────────────────────────────
# 2. EXPLORATORY DATA ANALYSIS (EDA)
# ─────────────────────────────────────────────
def run_eda(df: pd.DataFrame):
    """Perform and visualize EDA on IPL data - all charts in one big figure."""
    print("\n📊 Running Exploratory Data Analysis...")

    venue_counts = df["venue"].value_counts().head(10)
    has_venue    = not (len(venue_counts) == 1 and venue_counts.index[0] == "Unknown")

    # 3x2 grid — 6 charts in one window
    fig, axes = plt.subplots(3, 2, figsize=(18, 18))
    fig.suptitle("🏏 IPL — Complete Exploratory Data Analysis", fontsize=22, fontweight="bold", y=1.01)

    # Chart 1: Wins per team
    wins = df["match_winner"].value_counts().head(10)
    axes[0, 0].barh(wins.index[::-1], wins.values[::-1], color=sns.color_palette("husl", len(wins)))
    axes[0, 0].set_title("🏆 Top Teams by Match Wins", fontweight="bold", fontsize=13)
    axes[0, 0].set_xlabel("Number of Wins")
    for i, v in enumerate(wins.values[::-1]):
        axes[0, 0].text(v + 0.3, i, str(v), va="center", fontsize=9)
    axes[0, 0].spines[["top", "right"]].set_visible(False)

    # Chart 2: Score Distribution
    axes[0, 1].hist(df["team1_score"], bins=25, alpha=0.75, label="Team 1 Score", color="#e74c3c")
    axes[0, 1].hist(df["team2_score"], bins=25, alpha=0.75, label="Team 2 Score", color="#3498db")
    axes[0, 1].set_title("📊 Score Distribution", fontweight="bold", fontsize=13)
    axes[0, 1].set_xlabel("Runs Scored")
    axes[0, 1].set_ylabel("Frequency")
    axes[0, 1].legend()
    axes[0, 1].spines[["top", "right"]].set_visible(False)

    # Chart 3: Toss Decision Pie
    toss_counts = df["toss_decision"].value_counts()
    axes[1, 0].pie(
        toss_counts.values,
        labels=[f"{l.title()} ({v})" for l, v in zip(toss_counts.index, toss_counts.values)],
        autopct="%1.1f%%",
        colors=["#f39c12", "#27ae60"],
        startangle=90,
        wedgeprops=dict(edgecolor="white", linewidth=2),
        textprops=dict(fontsize=11)
    )
    axes[1, 0].set_title("🎲 Toss Decision: Bat vs Field", fontweight="bold", fontsize=13)

    # Chart 4: Avg Score by Season
    season_avg = df.groupby("season")["team1_score"].mean().sort_index()
    axes[1, 1].plot(season_avg.index, season_avg.values, marker="o", color="#8e44ad", linewidth=2.5, markersize=8)
    axes[1, 1].fill_between(season_avg.index, season_avg.values, alpha=0.2, color="#8e44ad")
    axes[1, 1].set_title("📈 Average Score by Season", fontweight="bold", fontsize=13)
    axes[1, 1].set_xlabel("Season")
    axes[1, 1].set_ylabel("Avg Runs")
    axes[1, 1].spines[["top", "right"]].set_visible(False)

    # Chart 5: Toss Winner vs Match Winner
    toss_win = (df["toss_winner"] == df["match_winner"]).value_counts()
    labels5  = ["Toss Winner Won", "Toss Winner Lost"]
    axes[2, 0].pie(
        toss_win.values,
        labels=[f"{l} ({v})" for l, v in zip(labels5, toss_win.values)],
        autopct="%1.1f%%",
        colors=["#2ecc71", "#e74c3c"],
        startangle=90,
        wedgeprops=dict(edgecolor="white", linewidth=2),
        textprops=dict(fontsize=11)
    )
    axes[2, 0].set_title("🎯 Toss Winner = Match Winner?", fontweight="bold", fontsize=13)

    # Chart 6: Venue (if available) else Team Win %
    if has_venue:
        vc = venue_counts.head(8)
        axes[2, 1].barh(vc.index[::-1], vc.values[::-1], color=sns.color_palette("coolwarm", len(vc))[::-1])
        axes[2, 1].set_title("🏟️ Top Venues by Matches Hosted", fontweight="bold", fontsize=13)
        axes[2, 1].set_xlabel("Number of Matches")
        for i, v in enumerate(vc.values[::-1]):
            axes[2, 1].text(v + 0.2, i, str(v), va="center", fontsize=9, fontweight="bold")
        axes[2, 1].spines[["top", "right"]].set_visible(False)
    else:
        total  = df["match_winner"].value_counts()
        played = (df["team1"].value_counts() + df["team2"].value_counts()).reindex(total.index, fill_value=1)
        win_pct = (total / played * 100).sort_values(ascending=True).head(10)
        axes[2, 1].barh(win_pct.index, win_pct.values, color=sns.color_palette("viridis", len(win_pct)))
        axes[2, 1].set_title("📊 Team Win Percentage", fontweight="bold", fontsize=13)
        axes[2, 1].set_xlabel("Win %")
        for i, v in enumerate(win_pct.values):
            axes[2, 1].text(v + 0.3, i, f"{v:.1f}%", va="center", fontsize=9)
        axes[2, 1].spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    plt.savefig("outputs/eda_analysis.png", dpi=150, bbox_inches="tight")
    print("   ✅ EDA chart saved: outputs/eda_analysis.png (6 charts in one image)")


# ─────────────────────────────────────────────
# 3. PLAYER PERFORMANCE ANALYSIS
# ─────────────────────────────────────────────
def player_performance_analysis(df: pd.DataFrame):
    """Analyze and visualize player batting & bowling stats."""
    print("\n👤 Analyzing Player Performance...")

    # --- Batting ---
    batting = df.groupby("batsman").agg(
        total_runs=("runs", "sum"),
        avg_runs=("runs", "mean"),
        total_fours=("fours", "sum"),
        total_sixes=("sixes", "sum"),
        innings=("runs", "count"),
    ).reset_index()
    batting["strike_rate"] = (batting["total_runs"] / df.groupby("batsman")["balls_faced"].sum().values) * 100
    batting = batting.sort_values("total_runs", ascending=False)

    # --- Bowling ---
    bowling = df.groupby("bowler").agg(
        total_wickets=("wickets", "sum"),
        total_runs_conceded=("runs_conceded", "sum"),
        overs=("overs_bowled", "sum"),
    ).reset_index()
    bowling["economy"] = bowling["total_runs_conceded"] / bowling["overs"]
    bowling = bowling.sort_values("total_wickets", ascending=False)

    # --- Plots ---
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle("🏏 IPL - Player Performance Analysis", fontsize=20, fontweight="bold")

    # Top batsmen - total runs
    top_bat = batting.head(8)
    bars = axes[0, 0].bar(top_bat["batsman"], top_bat["total_runs"],
                           color=sns.color_palette("rocket", len(top_bat)))
    axes[0, 0].set_title("Top Batsmen - Total Runs", fontweight="bold")
    axes[0, 0].set_xticklabels(top_bat["batsman"], rotation=35, ha="right", fontsize=8)
    axes[0, 0].set_ylabel("Total Runs")
    for bar in bars:
        axes[0, 0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
                        str(int(bar.get_height())), ha="center", fontsize=8)

    # Strike rate comparison
    axes[0, 1].scatter(batting["avg_runs"], batting["strike_rate"],
                       c=batting["total_sixes"], cmap="YlOrRd", s=100, edgecolors="gray")
    axes[0, 1].set_title("Avg Runs vs Strike Rate (color = Sixes)", fontweight="bold")
    axes[0, 1].set_xlabel("Average Runs per Innings")
    axes[0, 1].set_ylabel("Strike Rate")
    for _, row in batting.head(5).iterrows():
        axes[0, 1].annotate(row["batsman"].split()[-1],
                            (row["avg_runs"], row["strike_rate"]),
                            fontsize=7, xytext=(3, 3), textcoords="offset points")

    # Top bowlers - wickets
    top_bowl = bowling.head(8)
    axes[1, 0].barh(top_bowl["bowler"], top_bowl["total_wickets"],
                    color=sns.color_palette("mako", len(top_bowl)))
    axes[1, 0].set_title("Top Bowlers - Total Wickets", fontweight="bold")
    axes[1, 0].set_xlabel("Total Wickets")

    # Economy rates
    axes[1, 1].bar(top_bowl["bowler"], top_bowl["economy"],
                   color=sns.color_palette("crest", len(top_bowl)))
    axes[1, 1].set_title("Bowler Economy Rates (Lower is Better)", fontweight="bold")
    axes[1, 1].set_xticklabels(top_bowl["bowler"], rotation=35, ha="right", fontsize=8)
    axes[1, 1].set_ylabel("Economy Rate")

    plt.tight_layout()
    plt.savefig("outputs/player_performance.png", dpi=150, bbox_inches="tight")
    print("   ✅ Player analysis chart saved: player_performance.png")

    print("\n   🏏 Top 5 Batsmen:")
    print(batting[["batsman", "total_runs", "avg_runs", "strike_rate", "total_sixes"]].head(5).to_string(index=False))
    print("\n   🎯 Top 5 Bowlers:")
    print(bowling[["bowler", "total_wickets", "economy"]].head(5).to_string(index=False))

    return batting, bowling


# ─────────────────────────────────────────────
# 4. SCORE PREDICTION (ML - Linear Regression)
# ─────────────────────────────────────────────
def score_prediction(df: pd.DataFrame):
    """Predict first innings score using Linear Regression."""
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder
    from sklearn.metrics import mean_absolute_error, r2_score

    print("\n🎯 Score Prediction Model (Linear Regression)...")

    features = df[["fours", "sixes", "balls_faced", "overs_bowled"]].copy()
    target = df["team1_score"]

    X_train, X_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print(f"   📈 Mean Absolute Error : {mae:.2f} runs")
    print(f"   📈 R² Score            : {r2:.4f}")

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("🏏 Score Prediction - Linear Regression", fontsize=16, fontweight="bold")

    axes[0].scatter(y_test, y_pred, alpha=0.5, color="#e74c3c", edgecolors="gray", s=60)
    axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "b--", lw=2)
    axes[0].set_xlabel("Actual Score")
    axes[0].set_ylabel("Predicted Score")
    axes[0].set_title(f"Actual vs Predicted (R²={r2:.3f})")

    residuals = y_test - y_pred
    axes[1].hist(residuals, bins=25, color="#3498db", edgecolor="white")
    axes[1].axvline(0, color="red", linestyle="--", lw=2)
    axes[1].set_xlabel("Residual (Actual - Predicted)")
    axes[1].set_ylabel("Count")
    axes[1].set_title(f"Residuals Distribution (MAE={mae:.1f})")

    plt.tight_layout()
    plt.savefig("outputs/score_prediction.png", dpi=150, bbox_inches="tight")
    print("   ✅ Score prediction chart saved: score_prediction.png")

    return model


# ─────────────────────────────────────────────
# 5. MATCH WINNER PREDICTION (Random Forest)
# ─────────────────────────────────────────────
def match_winner_prediction(df: pd.DataFrame):
    """Predict match winner using Random Forest Classifier."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder
    from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

    print("\n🏆 Match Winner Prediction (Random Forest)...")

    le_team   = LabelEncoder()
    le_venue  = LabelEncoder()
    le_winner = LabelEncoder()

    df2 = df.copy()

    # ✅ Fix: fit le_team on ALL team columns at once — no unseen label errors
    all_teams = pd.concat([df2["team1"], df2["team2"], df2["toss_winner"], df2["match_winner"]]).unique()
    le_team.fit(all_teams)
    le_winner.fit(df2["match_winner"].unique())

    # ✅ Fix: replace any unknown team name with "Unknown" before encoding
    known_teams = set(le_team.classes_)
    for col in ["team1", "team2", "toss_winner"]:
        df2[col] = df2[col].apply(lambda x: x if x in known_teams else "Unknown")

    # Add "Unknown" to encoder if needed
    if "Unknown" not in known_teams:
        import numpy as np
        le_team.classes_ = np.append(le_team.classes_, "Unknown")

    df2["team1_enc"]        = le_team.transform(df2["team1"])
    df2["team2_enc"]        = le_team.transform(df2["team2"])
    df2["venue_enc"]        = le_venue.fit_transform(df2["venue"])
    df2["toss_winner_enc"]  = le_team.transform(df2["toss_winner"])
    df2["toss_decision_enc"]= (df2["toss_decision"] == "bat").astype(int)
    df2["winner_enc"]       = le_winner.fit_transform(df2["match_winner"])

    features = ["team1_enc", "team2_enc", "venue_enc",
                "toss_winner_enc", "toss_decision_enc",
                "team1_score", "team2_score"]
    X = df2[features]
    y = df2["winner_enc"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    print(f"   🎯 Accuracy: {acc * 100:.2f}%")
    print("\n   Classification Report:")

    # ✅ Fix: use only classes present in test set — avoids size mismatch error
    import numpy as np
    present_labels = np.unique(np.concatenate([y_test, y_pred]))
    present_names  = le_winner.inverse_transform(present_labels)
    print(classification_report(y_test, y_pred,
                                labels=present_labels,
                                target_names=present_names,
                                zero_division=0))

    # Feature importance
    importances = model.feature_importances_
    feat_df = pd.DataFrame({"Feature": features, "Importance": importances}).sort_values("Importance", ascending=True)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("🏏 Match Winner Prediction - Random Forest", fontsize=16, fontweight="bold")

    axes[0].barh(feat_df["Feature"], feat_df["Importance"],
                 color=sns.color_palette("viridis", len(feat_df)))
    axes[0].set_title("Feature Importances", fontweight="bold")
    axes[0].set_xlabel("Importance Score")

    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm[:8, :8], annot=True, fmt="d", cmap="Blues",
                ax=axes[1], linewidths=0.5)
    axes[1].set_title(f"Confusion Matrix (Accuracy: {acc*100:.1f}%)", fontweight="bold")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")

    plt.tight_layout()
    plt.savefig("outputs/match_winner_prediction.png", dpi=150, bbox_inches="tight")
    print("   ✅ Match winner chart saved: match_winner_prediction.png")

    return model


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("   🏏  IPL DATA SCIENCE PROJECT  🏏")
    print("=" * 55)

    # Step 1: Load Data
    df = fetch_ipl_matches(API_KEY)

    # Step 2: EDA
    run_eda(df)

    # Step 3: Player Analysis
    batting_stats, bowling_stats = player_performance_analysis(df)

    # Step 4: Score Prediction
    score_model = score_prediction(df)





    # Step 5: Winner Prediction
    winner_model = match_winner_prediction(df)

    # Step 6: Save ML Models
    import pickle
    import os

    os.makedirs("models", exist_ok=True)

    with open("models/score_prediction_model.pkl", "wb") as f:
        pickle.dump(score_model, f)
    print("💾 Score Prediction Model saved → models/score_prediction_model.pkl")

    with open("models/match_winner_model.pkl", "wb") as f:
        pickle.dump(winner_model, f)
    print("💾 Match Winner Model saved → models/match_winner_model.pkl")







    # ── Show ALL charts together at the end ──
    print("\n📊 Opening all dashboards together...")
    print("   1. EDA Analysis (6 charts)      -> outputs/eda_analysis.png")
    print("   2. Player Performance (4 charts) -> outputs/player_performance.png")
    print("   3. Score Prediction (2 charts)   -> outputs/score_prediction.png")
    print("   4. Match Winner Model (2 charts) -> outputs/match_winner_prediction.png")
    plt.show()  # Shows ALL 4 figure windows at once

    print("\n✅ All steps completed! Check the output folder for all charts.")
    print("=" * 55)