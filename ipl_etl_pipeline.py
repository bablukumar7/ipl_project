"""
====================================================
🏏 IPL ETL PIPELINE
====================================================
E - Extract  : CricAPI ya sample data se fetch karo
T - Transform: Clean, validate, feature engineer karo
L - Load     : SQLite DB + CSV mein save karo
====================================================
"""

import numpy as np
import pandas as pd
import sqlite3
import os
import json
import requests
import logging
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# LOGGING SETUP
# ─────────────────────────────────────────────
import sys
import io

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("logs/etl_pipeline.log", encoding="utf-8"),  # ✅ UTF-8 for log file
        logging.StreamHandler(stream=io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace"))  # ✅ UTF-8 for console
    ]
)
log = logging.getLogger("IPL-ETL")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
API_KEY   = "23192be6-6d1a-40a1-93d7-99b1ec0130e9"   # 🔑 Replace with your key
BASE_URL  = "https://api.cricapi.com/v1/"
DB_PATH   = "database/ipl_data.db"
CSV_PATH  = "data/ipl_clean_data.csv"

TEAMS = [
    "Mumbai Indians", "Chennai Super Kings", "Royal Challengers Bangalore",
    "Kolkata Knight Riders", "Delhi Capitals", "Sunrisers Hyderabad",
    "Rajasthan Royals", "Punjab Kings", "Lucknow Super Giants", "Gujarat Titans"
]

VENUES = [
    "Wankhede Stadium", "M. A. Chidambaram Stadium", "Eden Gardens",
    "Arun Jaitley Stadium", "Rajiv Gandhi Intl. Stadium",
    "Sawai Mansingh Stadium", "Punjab Cricket Association Stadium",
    "Narendra Modi Stadium"
]

BATSMEN = [
    "Virat Kohli", "Rohit Sharma", "MS Dhoni", "KL Rahul", "Shubman Gill",
    "Hardik Pandya", "Suryakumar Yadav", "David Warner", "Jos Buttler",
    "Faf du Plessis", "AB de Villiers", "Chris Gayle"
]

BOWLERS = [
    "Jasprit Bumrah", "Rashid Khan", "Yuzvendra Chahal", "Mohammed Shami",
    "Trent Boult", "Kagiso Rabada", "Dwayne Bravo", "Harbhajan Singh"
]


# ════════════════════════════════════════════
# STEP 1 — EXTRACT
# ════════════════════════════════════════════
class Extractor:
    """Fetch raw IPL data from API or generate sample."""

    def __init__(self, api_key: str):
        self.api_key = api_key

    def _api_get(self, endpoint: str, extra_params: dict = {}, retries: int = 3) -> dict:
        """Robust API caller with retry, rate-limit & auth error handling."""
        import time
        url    = f"{BASE_URL}{endpoint}"
        params = {"apikey": self.api_key, **extra_params}
        for attempt in range(1, retries + 1):
            try:
                resp = requests.get(url, params=params, timeout=10)
                if resp.status_code == 429:
                    wait = 2 ** attempt
                    log.warning(f"Rate limit hit. Retrying in {wait}s ({attempt}/{retries})...")
                    time.sleep(wait)
                    continue
                if resp.status_code == 401:
                    log.error("Invalid API Key! Check key at cricketdata.org")
                    return {}
                resp.raise_for_status()
                data = resp.json()
                if data.get("status") == "success":
                    return data
                log.warning(f"API error: {data.get('reason', 'unknown')}")
                return {}
            except requests.exceptions.ConnectionError:
                log.warning(f"No internet connection (attempt {attempt}/{retries})")
            except requests.exceptions.Timeout:
                log.warning(f"Request timed out (attempt {attempt}/{retries})")
            except Exception as e:
                log.error(f"Unexpected error: {e}")
                return {}
        return {}

    def _map_match(self, m: dict) -> dict:
        """Map raw CricAPI match dict to our standard column schema."""
        teams  = m.get("teams", [])
        t1     = teams[0] if len(teams) > 0 else "Unknown"
        t2     = teams[1] if len(teams) > 1 else "Unknown"
        scores = m.get("score", [])

        def get_score(i):
            return int(scores[i].get("r", 0) or 0) if i < len(scores) else 0

        s1     = get_score(0)
        s2     = get_score(1)
        winner = m.get("matchWinner", "").strip()
        if not winner or winner == "TBD":
            winner = t1 if s1 >= s2 else t2

        season = 2024
        try:
            season = int(m.get("dateTimeGMT", "2024")[:4])
        except (ValueError, TypeError):
            pass

        toss_dec = m.get("tossChoice", "bat").lower()
        if toss_dec not in ["bat", "field"]:
            toss_dec = "bat"

        return {
            "match_id":      m.get("id", ""),
            "season":        season,
            "date":          m.get("dateTimeGMT", "2024-01-01")[:10],
            "venue":         m.get("venue", "Unknown") or "Unknown",
            "team1":         t1,
            "team2":         t2,
            "toss_winner":   m.get("tossWinner", t1),
            "toss_decision": toss_dec,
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

    def from_api(self) -> pd.DataFrame:
        """
        Multi-endpoint fetch strategy:
          1. currentMatches  (live/recent)
          2. matches         (broader, if < 5 IPL found)
          3. sample_data     (offline fallback)
        """
        log.info("[EXTRACT] Fetching from CricAPI (multi-endpoint)...")
        all_matches = []

        # Endpoint 1
        log.info("  Trying: currentMatches ...")
        data = self._api_get("currentMatches", {"offset": 0})
        if data:
            raw = data.get("data", [])
            IPL_KEYWORDS = ["ipl", "indian premier", "t20 ", "india"]
            ipl = [m for m in raw if any(kw in m.get("name", "").lower() for kw in IPL_KEYWORDS)]
            log.info(f"  currentMatches: {len(ipl)} IPL / {len(raw)} total")
            all_matches.extend(ipl)

        # Endpoint 2 (top-up)
        if len(all_matches) < 5:
            log.info("  Trying: matches ...")
            data2 = self._api_get("matches", {"offset": 0})
            if data2:
                raw2 = data2.get("data", [])
                ipl2 = [m for m in raw2 if any(kw in m.get("name", "").lower() for kw in IPL_KEYWORDS)]
                seen = {m.get("id") for m in all_matches}
                new  = [m for m in ipl2 if m.get("id") not in seen]
                log.info(f"  matches: {len(new)} new IPL matches added")
                all_matches.extend(new)

        if not all_matches:
            log.warning("No IPL matches from API. Using sample data.")
            return self.sample_data()

        rows   = [self._map_match(m) for m in all_matches]
        df     = pd.DataFrame(rows)
        sample = self.sample_data()

        # Pad with sample rows so ML models have enough data
        if len(df) < len(sample):
            extra = sample.iloc[len(df):].reset_index(drop=True)
            df    = pd.concat([df, extra], ignore_index=True)
            log.info(f"  Padded {len(extra)} sample rows for ML support.")

        log.info(f"  Final dataset: {len(df)} rows, {len(df.columns)} cols.")
        return df

    def from_csv(self, path: str) -> pd.DataFrame:
        """Load from existing CSV."""
        log.info(f"📂 [EXTRACT] Loading from CSV: {path}")
        df = pd.read_csv(path)
        log.info(f"   ✅ Loaded {len(df)} rows from CSV.")
        return df

    def sample_data(self) -> pd.DataFrame:
        """Generate realistic IPL sample dataset."""
        log.info("🧪 [EXTRACT] Generating sample IPL data...")
        np.random.seed(42)
        n = 500

        team1 = np.random.choice(TEAMS, n)
        team2 = np.array([np.random.choice([t for t in TEAMS if t != t1]) for t1 in team1])
        toss_winner = np.where(np.random.rand(n) > 0.5, team1, team2)
        toss_decision = np.random.choice(["bat", "field"], n)
        team1_score = np.random.randint(120, 240, n)
        team2_score = np.random.randint(110, 235, n)
        match_winner = np.where(team1_score > team2_score, team1, team2)

        # Inject some nulls to simulate real dirty data
        team2_score_dirty = team2_score.astype(float)
        null_idx = np.random.choice(n, size=20, replace=False)
        team2_score_dirty[null_idx] = np.nan

        df = pd.DataFrame({
            "match_id":       range(1, n + 1),
            "season":         np.random.choice(range(2015, 2025), n),
            "date":           pd.date_range("2015-04-01", periods=n, freq="3D").strftime("%Y-%m-%d"),
            "venue":          np.random.choice(VENUES, n),
            "team1":          team1,
            "team2":          team2,
            "toss_winner":    toss_winner,
            "toss_decision":  toss_decision,
            "team1_score":    team1_score,
            "team2_score":    team2_score_dirty,
            "match_winner":   match_winner,
            "batsman":        np.random.choice(BATSMEN, n),
            "runs":           np.random.randint(0, 130, n),
            "balls_faced":    np.random.randint(5, 95, n),
            "fours":          np.random.randint(0, 15, n),
            "sixes":          np.random.randint(0, 9, n),
            "bowler":         np.random.choice(BOWLERS, n),
            "wickets":        np.random.randint(0, 6, n),
            "overs_bowled":   np.round(np.random.uniform(2, 4), 1),
            "runs_conceded":  np.random.randint(15, 60, n),
        })

        log.info(f"   ✅ Sample data created: {len(df)} rows, {len(df.columns)} cols.")
        return df


# ════════════════════════════════════════════
# STEP 2 — TRANSFORM
# ════════════════════════════════════════════
class Transformer:
    """Clean, validate, and engineer features from raw data."""

    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self.report = {}

    def run(self) -> pd.DataFrame:
        log.info("🔄 [TRANSFORM] Starting transformation pipeline...")
        self._validate_schema()
        self._handle_nulls()
        self._fix_dtypes()
        self._remove_duplicates()
        self._validate_values()
        self._feature_engineering()
        self._print_report()
        log.info(f"   ✅ Transformation complete: {len(self.df)} rows.")
        return self.df

    def _validate_schema(self):
        required = ["match_id", "team1", "team2", "team1_score", "match_winner"]
        missing = [c for c in required if c not in self.df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
        log.info(f"   ✔ Schema OK — {len(self.df.columns)} columns present.")

    def _handle_nulls(self):
        before = self.df.isnull().sum().sum()
        # Fill numeric nulls with median
        num_cols = self.df.select_dtypes(include=np.number).columns
        for col in num_cols:
            if self.df[col].isnull().any():
                median_val = self.df[col].median()
                self.df[col].fillna(median_val, inplace=True)
                log.info(f"   ↳ Null fill [{col}] with median={median_val:.1f}")
        # Fill string nulls with 'Unknown'
        str_cols = self.df.select_dtypes(include="object").columns
        self.df[str_cols] = self.df[str_cols].fillna("Unknown")
        after = self.df.isnull().sum().sum()
        self.report["nulls_fixed"] = int(before - after)
        log.info(f"   ✔ Nulls handled: {before} → {after}")

    def _fix_dtypes(self):
        if "season" in self.df.columns:
            self.df["season"] = self.df["season"].astype(int)
        if "match_id" in self.df.columns:
            self.df["match_id"] = self.df["match_id"].astype(str)
        for col in ["team1_score", "team2_score", "runs", "wickets"]:
            if col in self.df.columns:
                self.df[col] = pd.to_numeric(self.df[col], errors="coerce").fillna(0).astype(int)
        log.info("   ✔ Data types fixed.")

    def _remove_duplicates(self):
        before = len(self.df)
        self.df.drop_duplicates(subset=["match_id"], inplace=True)
        removed = before - len(self.df)
        self.report["duplicates_removed"] = removed
        log.info(f"   ✔ Duplicates removed: {removed}")

    def _validate_values(self):
        # Score range check
        invalid_scores = ((self.df["team1_score"] < 50) | (self.df["team1_score"] > 300))
        self.df = self.df[~invalid_scores]
        self.report["invalid_rows_dropped"] = int(invalid_scores.sum())
        log.info(f"   ✔ Invalid score rows dropped: {invalid_scores.sum()}")

        # Toss decision check
        valid_toss = ["bat", "field"]
        self.df = self.df[self.df["toss_decision"].isin(valid_toss + ["Unknown"])]

    def _feature_engineering(self):
        log.info("   🔧 Feature Engineering...")

        # Strike rate
        if "runs" in self.df.columns and "balls_faced" in self.df.columns:
            self.df["strike_rate"] = (
                self.df["runs"] / self.df["balls_faced"].replace(0, 1) * 100
            ).round(2)

        # Economy rate
        if "runs_conceded" in self.df.columns and "overs_bowled" in self.df.columns:
            self.df["economy_rate"] = (
                self.df["runs_conceded"] / self.df["overs_bowled"].replace(0, 1)
            ).round(2)

        # Score difference
        if "team1_score" in self.df.columns and "team2_score" in self.df.columns:
            self.df["score_diff"] = self.df["team1_score"] - self.df["team2_score"]

        # Toss advantage (did toss winner win the match?)
        if "toss_winner" in self.df.columns and "match_winner" in self.df.columns:
            self.df["toss_advantage"] = (
                self.df["toss_winner"] == self.df["match_winner"]
            ).astype(int)

        # High score flag
        if "team1_score" in self.df.columns:
            self.df["is_high_score"] = (self.df["team1_score"] >= 180).astype(int)

        # Boundary count
        if "fours" in self.df.columns and "sixes" in self.df.columns:
            self.df["total_boundaries"] = self.df["fours"] + self.df["sixes"]

        log.info("   ✅ New features: strike_rate, economy_rate, score_diff, toss_advantage, is_high_score, total_boundaries")

    def _print_report(self):
        log.info("   📋 Transform Report:")
        for k, v in self.report.items():
            log.info(f"      {k}: {v}")


# ════════════════════════════════════════════
# STEP 3 — LOAD
# ════════════════════════════════════════════
class Loader:
    """Load clean data into SQLite DB and CSV."""

    def __init__(self, df: pd.DataFrame):
        self.df = df

    def to_csv(self, path: str = CSV_PATH):
        self.df.to_csv(path, index=False)
        log.info(f"💾 [LOAD] CSV saved → {path}  ({len(self.df)} rows)")

    def to_sqlite(self, db_path: str = DB_PATH):
        log.info(f"🗄️  [LOAD] Loading into SQLite → {db_path}")
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()

        # matches table
        match_cols = [
            "match_id", "season", "date", "venue", "team1", "team2",
            "toss_winner", "toss_decision", "team1_score", "team2_score",
            "match_winner", "score_diff", "toss_advantage", "is_high_score"
        ]
        match_cols = [c for c in match_cols if c in self.df.columns]
        matches_df = self.df[match_cols].drop_duplicates("match_id")
        matches_df.to_sql("matches", conn, if_exists="replace", index=False)
        log.info(f"   ✔ Table 'matches' loaded: {len(matches_df)} rows")

        # players table
        player_cols = [
            "match_id", "batsman", "runs", "balls_faced", "fours", "sixes",
            "strike_rate", "total_boundaries", "bowler", "wickets",
            "overs_bowled", "runs_conceded", "economy_rate"
        ]
        player_cols = [c for c in player_cols if c in self.df.columns]
        players_df = self.df[player_cols]
        players_df.to_sql("players", conn, if_exists="replace", index=False)
        log.info(f"   ✔ Table 'players' loaded: {len(players_df)} rows")

        # Verify
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
        tables = [r[0] for r in cursor.fetchall()]
        log.info(f"   ✅ SQLite tables created: {tables}")
        conn.close()

    def summary(self):
        log.info("\n" + "="*50)
        log.info("📊 FINAL LOADED DATA SUMMARY")
        log.info("="*50)
        log.info(f"   Total Rows     : {len(self.df)}")
        log.info(f"   Total Columns  : {len(self.df.columns)}")
        log.info(f"   Seasons        : {sorted(self.df['season'].unique()) if 'season' in self.df.columns else 'N/A'}")
        log.info(f"   Teams          : {self.df['team1'].nunique() if 'team1' in self.df.columns else 'N/A'}")
        log.info(f"   Null Values    : {self.df.isnull().sum().sum()}")
        log.info("="*50)


# ════════════════════════════════════════════
# PIPELINE RUNNER
# ════════════════════════════════════════════
def run_etl_pipeline(source: str = "sample", csv_path: str = None):
    """
    Run the complete ETL pipeline.

    Args:
        source: 'api' | 'csv' | 'sample'
        csv_path: path to CSV file (only if source='csv')
    """
    start = datetime.now()
    log.info("="*55)
    log.info("   🏏  IPL ETL PIPELINE STARTED")
    log.info(f"   Source: {source.upper()}")
    log.info("="*55)

    # ── EXTRACT ──
    extractor = Extractor(api_key=API_KEY)
    if source == "api":
        raw_df = extractor.from_api()
    elif source == "csv" and csv_path:
        raw_df = extractor.from_csv(csv_path)
    else:
        raw_df = extractor.sample_data()

    log.info(f"   Raw data shape: {raw_df.shape}")

    # ── TRANSFORM ──
    transformer = Transformer(raw_df)
    clean_df = transformer.run()

    # ── LOAD ──
    loader = Loader(clean_df)
    loader.to_csv()
    loader.to_sqlite()
    loader.summary()

    elapsed = (datetime.now() - start).seconds
    log.info(f"\n✅ ETL Pipeline completed in {elapsed}s")
    log.info(f"   CSV  → {CSV_PATH}")
    log.info(f"   DB   → {DB_PATH}")
    log.info("="*55)

    return clean_df


# ─────────────────────────────────────────────
# SAMPLE QUERIES (after ETL)
# ─────────────────────────────────────────────
def run_sample_queries(db_path: str = DB_PATH):
    """Run some SQL queries on the loaded IPL database."""
    log.info("\n🔍 Running Sample SQL Queries on IPL DB...")
    conn = sqlite3.connect(db_path)

    queries = {
        "Top 5 Teams by Wins": """
            SELECT match_winner AS team, COUNT(*) AS wins
            FROM matches GROUP BY match_winner
            ORDER BY wins DESC LIMIT 5
        """,
        "Toss Advantage Rate": """
            SELECT ROUND(AVG(toss_advantage) * 100, 2) AS toss_win_pct
            FROM matches
        """,
        "Avg Score by Season": """
            SELECT season, ROUND(AVG(team1_score), 1) AS avg_score
            FROM matches GROUP BY season ORDER BY season
        """,
        "Top 5 Batsmen": """
            SELECT batsman, SUM(runs) AS total_runs,
                   ROUND(AVG(strike_rate), 2) AS avg_strike_rate
            FROM players GROUP BY batsman
            ORDER BY total_runs DESC LIMIT 5
        """,
    }

    for title, query in queries.items():
        print(f"\n📊 {title}:")
        print("-" * 40)
        result = pd.read_sql_query(query, conn)
        print(result.to_string(index=False))

    conn.close()


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    # Run ETL Pipeline (change source='api' for live data)
    clean_data = run_etl_pipeline(source="sample")

    # Run sample SQL queries on loaded DB
    run_sample_queries()