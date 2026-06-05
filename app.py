"""
====================================================
🏏 IPL DATA SCIENCE DASHBOARD — Streamlit
====================================================
Run karo:
    pip install streamlit plotly scikit-learn requests
    streamlit run ipl_dashboard.py
====================================================
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import requests
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="IPL Data Science Dashboard",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main { padding-top: 0.5rem; }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px; border-radius: 10px;
        color: white; text-align: center;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
    }
    .header-container {
        background: linear-gradient(135deg, #1565c0 0%, #0277bd 100%);
        padding: 30px; border-radius: 15px;
        margin-bottom: 20px; color: white;
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# ETL PIPELINE IMPORT
# ─────────────────────────────────────────────
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from ipl_etl_pipeline import run_etl_pipeline, Extractor, Transformer, CSV_PATH, DB_PATH
    ETL_AVAILABLE = True
except ImportError:
    ETL_AVAILABLE = False

# ─────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────
BASE_URL = "https://api.cricapi.com/v1/"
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

# ─────────────────────────────────────────────
# DATA FUNCTIONS
# ─────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def generate_sample_data() -> pd.DataFrame:
    np.random.seed(42)
    n = 300
    team1 = np.random.choice(TEAMS, n)
    team2 = np.array([np.random.choice([t for t in TEAMS if t != t1]) for t1 in team1])
    toss_winner   = np.where(np.random.rand(n) > 0.5, team1, team2)
    toss_decision = np.random.choice(["bat", "field"], n)
    team1_score   = np.random.randint(130, 230, n)
    team2_score   = np.random.randint(120, 225, n)
    match_winner  = np.where(team1_score > team2_score, team1, team2)
    seasons       = np.random.choice(range(2015, 2025), n)
    venue         = np.random.choice(VENUES, n)
    player_data   = [{
        "batsman":       np.random.choice(BATSMEN),
        "runs":          np.random.randint(0, 120),
        "balls_faced":   np.random.randint(5, 90),
        "fours":         np.random.randint(0, 14),
        "sixes":         np.random.randint(0, 8),
        "bowler":        np.random.choice(BOWLERS),
        "wickets":       np.random.randint(0, 5),
        "overs_bowled":  round(np.random.uniform(2, 4), 1),
        "runs_conceded": np.random.randint(15, 55),
    } for _ in range(n)]
    match_df = pd.DataFrame({
        "match_id": range(1, n+1), "season": seasons, "venue": venue,
        "team1": team1, "team2": team2, "toss_winner": toss_winner,
        "toss_decision": toss_decision, "team1_score": team1_score,
        "team2_score": team2_score, "match_winner": match_winner,
    })
    return pd.concat([match_df, pd.DataFrame(player_data)], axis=1)


@st.cache_data(show_spinner=False)
def fetch_from_api(api_key: str) -> pd.DataFrame:
    IPL_KEYWORDS = ["ipl", "indian premier", "t20 ", "india"]
    all_matches  = []
    for endpoint in ["currentMatches", "matches"]:
        try:
            resp = requests.get(f"{BASE_URL}{endpoint}",
                                params={"apikey": api_key, "offset": 0}, timeout=10)
            data = resp.json()
            if data.get("status") == "success":
                raw = data.get("data", [])
                ipl = [m for m in raw if any(kw in m.get("name","").lower() for kw in IPL_KEYWORDS)]
                seen = {m.get("id") for m in all_matches}
                all_matches.extend([m for m in ipl if m.get("id") not in seen])
        except Exception:
            pass
        if len(all_matches) >= 5:
            break
    if not all_matches:
        return generate_sample_data()
    rows = []
    for m in all_matches:
        teams  = m.get("teams", [])
        scores = m.get("score", [])
        t1 = teams[0] if teams else "Unknown"
        t2 = teams[1] if len(teams) > 1 else "Unknown"
        s1 = int(scores[0].get("r", 0) or 0) if scores else 0
        s2 = int(scores[1].get("r", 0) or 0) if len(scores) > 1 else 0
        winner = m.get("matchWinner","").strip() or (t1 if s1 >= s2 else t2)
        season = 2024
        try: season = int(m.get("dateTimeGMT","2024")[:4])
        except: pass
        td = m.get("tossChoice","bat").lower()
        rows.append({
            "match_id": m.get("id",""), "season": season,
            "venue": m.get("venue","Unknown") or "Unknown",
            "team1": t1, "team2": t2, "toss_winner": m.get("tossWinner", t1),
            "toss_decision": td if td in ["bat","field"] else "bat",
            "team1_score": s1, "team2_score": float(s2), "match_winner": winner,
            "batsman":"Unknown","runs":0,"balls_faced":1,"fours":0,"sixes":0,
            "bowler":"Unknown","wickets":0,"overs_bowled":4.0,"runs_conceded":30,
        })
    df     = pd.DataFrame(rows)
    sample = generate_sample_data()
    if len(df) < len(sample):
        df = pd.concat([df, sample.iloc[len(df):].reset_index(drop=True)], ignore_index=True)
    return df


@st.cache_data(show_spinner=False)
def get_batting_bowling(df):
    batting = df.groupby("batsman").agg(
        total_runs=("runs","sum"), avg_runs=("runs","mean"),
        total_fours=("fours","sum"), total_sixes=("sixes","sum"),
        matches=("runs","count"),
    ).reset_index()
    bf = df.groupby("batsman")["balls_faced"].sum().reindex(batting["batsman"]).fillna(1).values
    batting["strike_rate"] = (batting["total_runs"] / np.where(bf==0,1,bf)) * 100
    batting = batting.sort_values("total_runs", ascending=False).reset_index(drop=True)

    bowling = df.groupby("bowler").agg(
        total_wickets=("wickets","sum"),
        total_runs_conceded=("runs_conceded","sum"),
        overs=("overs_bowled","sum"),
        matches=("wickets","count"),
    ).reset_index()
    bowling["economy"] = bowling["total_runs_conceded"] / bowling["overs"].replace(0,1)
    bowling = bowling.sort_values("total_wickets", ascending=False).reset_index(drop=True)
    return batting, bowling


@st.cache_resource(show_spinner=False)
def train_models(_df):
    df = _df.copy()
    le_team   = LabelEncoder()
    le_venue  = LabelEncoder()
    le_winner = LabelEncoder()
    all_teams = pd.concat([df["team1"],df["team2"],df["toss_winner"],df["match_winner"]]).unique()
    le_team.fit(all_teams)
    le_winner.fit(df["match_winner"].unique())
    known = set(le_team.classes_)
    for col in ["team1","team2","toss_winner"]:
        df[col] = df[col].apply(lambda x: x if x in known else "Unknown")
    if "Unknown" not in known:
        le_team.classes_ = np.append(le_team.classes_, "Unknown")
    df["team1_enc"]         = le_team.transform(df["team1"])
    df["team2_enc"]         = le_team.transform(df["team2"])
    df["venue_enc"]         = le_venue.fit_transform(df["venue"])
    df["toss_winner_enc"]   = le_team.transform(df["toss_winner"])
    df["toss_decision_enc"] = (df["toss_decision"] == "bat").astype(int)
    df["winner_enc"]        = le_winner.fit_transform(df["match_winner"])

    feats  = ["team1_enc","team2_enc","venue_enc","toss_winner_enc","toss_decision_enc","team1_score","team2_score"]
    X, y   = df[feats], df["winner_enc"]
    Xtr,Xte,ytr,yte = train_test_split(X, y, test_size=0.2, random_state=42)
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(Xtr, ytr)
    rf_acc = accuracy_score(yte, rf.predict(Xte))

    Xs, ys = df[["fours","sixes","balls_faced","overs_bowled"]], df["team1_score"]
    Xstr,Xste,ystr,yste = train_test_split(Xs, ys, test_size=0.2, random_state=42)
    lr = LinearRegression(); lr.fit(Xstr, ystr)
    lr_pred = lr.predict(Xste)
    lr_mae  = mean_absolute_error(yste, lr_pred)
    lr_r2   = r2_score(yste, lr_pred)

    return rf, lr, le_team, le_venue, le_winner, rf_acc, lr_mae, lr_r2, feats, Xste, yste, lr_pred, df


# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🏏 IPL Dashboard")
    st.markdown("---")

    st.markdown("### 📌 Navigation")
    page = st.radio(
        "Go to:",
        ["🏠 Home", "📊 Data Overview", "🏆 Team Analytics",
         "👥 Player Insights", "🎯 Score Prediction",
         "🏅 Winner Prediction", "📈 Advanced Analysis"],
    )

    st.markdown("---")
    st.markdown("### ⚙️ Data Source")
    data_source = st.radio("Source:", ["🧪 Sample Data", "🔌 ETL Pipeline", "🌐 Live API"])
    api_key = ""
    if data_source in ["🌐 Live API", "🔌 ETL Pipeline"]:
        api_key = st.text_input("🔑 CricAPI Key", type="password",
                                 help="cricketdata.org se key lo — ETL aur Live API dono ke liye")
        if not api_key:
            st.caption("⚠️ Key nahi hai → sample data use hoga")
    if data_source == "🔌 ETL Pipeline" and not ETL_AVAILABLE:
        st.warning("⚠️ ipl_etl_pipeline.py same folder mein nahi hai!")
    use_sample = (data_source == "🧪 Sample Data")

    st.markdown("---")
    st.markdown("### 📅 Filters")

# ─────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────
with st.spinner("📡 Loading IPL data..."):
    if data_source == "🔌 ETL Pipeline":
        if ETL_AVAILABLE:
            try:
                os.makedirs("data", exist_ok=True)
                os.makedirs("database", exist_ok=True)
                os.makedirs("logs", exist_ok=True)
                # ✅ API key use karo agar diya hai, warna sample
                etl_source = "api" if api_key and api_key != "YOUR_API_KEY_HERE" else "sample"
                with st.spinner(f"🔄 ETL Pipeline running (source={etl_source})..."):
                    df_raw = run_etl_pipeline(source=etl_source)
                src_label = "🌐 Live API" if etl_source == "api" else "🧪 Sample"
                st.sidebar.success(f"✅ ETL done! ({src_label}, {len(df_raw)} rows)")
            except Exception as e:
                st.sidebar.error(f"❌ ETL Error: {e}")
                df_raw = generate_sample_data()
        else:
            st.sidebar.error("❌ ipl_etl_pipeline.py not found!")
            df_raw = generate_sample_data()
    elif data_source == "🌐 Live API":
        df_raw = fetch_from_api(api_key)
        st.sidebar.success(f"✅ API: {len(df_raw)} rows loaded!")
    else:
        df_raw = generate_sample_data()
        st.sidebar.success("✅ Sample data loaded!")

with st.sidebar:
    season_filter = st.multiselect("Season", sorted(df_raw["season"].unique()),
                                   default=sorted(df_raw["season"].unique()))
    team_filter   = st.multiselect("Team", TEAMS, default=TEAMS)
    st.markdown("---")
    c1,c2 = st.columns(2)
    c1.metric("Matches", len(df_raw))
    c2.metric("Teams",   df_raw["team1"].nunique())
    c1.metric("Venues",  df_raw["venue"].nunique())
    c2.metric("Seasons", df_raw["season"].nunique())

df = df_raw[
    df_raw["season"].isin(season_filter) &
    (df_raw["team1"].isin(team_filter) | df_raw["team2"].isin(team_filter))
].copy()

if df.empty:
    st.warning("⚠️ No data matches filters. Reset in sidebar.")
    st.stop()

batting, bowling = get_batting_bowling(df)

# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.markdown("""
<div class="header-container">
    <h1 style="margin:0;font-size:40px">🏏 IPL DATA SCIENCE DASHBOARD</h1>
    <p style="margin:10px 0 0 0;font-size:16px;opacity:0.9">
        Advanced Analytics | Real-time Predictions | Interactive Visualizations
    </p>
</div>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════
# PAGE 1 — HOME
# ═══════════════════════════════════════════════════════
if page == "🏠 Home":
    c1,c2,c3,c4 = st.columns(4)
    for col, val, lbl in zip(
        [c1,c2,c3,c4],
        [len(df), df["team1_score"].mean(), df["match_winner"].nunique(), "2"],
        ["Total Matches", "Avg Score", "Teams", "ML Models"]
    ):
        col.markdown(f"""
        <div class="metric-card">
            <h2 style="margin:0">{int(val) if isinstance(val,float) else val}</h2>
            <p style="margin:4px 0 0 0">{lbl}</p>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("🎯 Project Features")
        st.markdown("""
        - ✅ **Real-time Data** — CricAPI integration
        - ✅ **ETL Pipeline** — Robust data processing
        - ✅ **EDA Analysis** — 7 interactive charts
        - ✅ **Player Stats** — Batting & bowling metrics
        - ✅ **Score Prediction** — Linear Regression
        - ✅ **Winner Prediction** — Random Forest
        - ✅ **Player Comparison** — Head-to-head tool
        - ✅ **Correlation Analysis** — Heatmap & trends
        """)
    with col2:
        st.subheader("💾 Tech Stack")
        for tech, tool in {
            "Language": "Python 3.11",
            "Data": "NumPy, Pandas",
            "Visualization": "Plotly (interactive)",
            "ML": "Scikit-learn",
            "API": "CricAPI (cricketdata.org)",
            "Dashboard": "Streamlit"
        }.items():
            st.write(f"**{tech}:** {tool}")

    st.markdown("---")
    st.subheader("📊 Score Overview")
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=df["team1_score"], name="Team 1", marker_color="#e74c3c", opacity=0.75, nbinsx=30))
    fig.add_trace(go.Histogram(x=df["team2_score"], name="Team 2", marker_color="#3498db", opacity=0.75, nbinsx=30))
    fig.update_layout(barmode="overlay", title="IPL Score Distribution", xaxis_title="Runs", height=380)
    st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════
# PAGE 2 — DATA OVERVIEW
# ═══════════════════════════════════════════════════════
elif page == "📊 Data Overview":
    st.header("📊 Data Overview")
    tab1, tab2, tab3 = st.tabs(["📈 Statistics", "🗂️ Data Preview", "📉 Distributions"])

    with tab1:
        c1,c2,c3 = st.columns(3)
        c1.metric("Mean Score (T1)", f"{df['team1_score'].mean():.0f}")
        c2.metric("Mean Score (T2)", f"{df['team2_score'].mean():.0f}")
        c3.metric("Max Score",       f"{max(df['team1_score'].max(), df['team2_score'].max())}")
        st.dataframe(df[["team1_score","team2_score","runs","wickets"]].describe().T,
                     use_container_width=True)

    with tab2:
        n_rows = st.slider("Show rows:", 5, 50, 10)
        st.dataframe(df.head(n_rows), use_container_width=True)
        st.download_button("📥 Download CSV", df.to_csv(index=False),
                           "ipl_data.csv", "text/csv")

    with tab3:
        c1,c2 = st.columns(2)
        with c1:
            fig = go.Figure()
            fig.add_trace(go.Box(y=df["team1_score"], name="Team 1", marker_color="#e74c3c"))
            fig.add_trace(go.Box(y=df["team2_score"], name="Team 2", marker_color="#3498db"))
            fig.update_layout(title="Score Box Plot", height=400)
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            fig = go.Figure()
            fig.add_trace(go.Violin(y=df["team1_score"], name="Team 1", side="negative",
                                    line_color="#e74c3c", fillcolor="#e74c3c", opacity=0.6))
            fig.add_trace(go.Violin(y=df["team2_score"], name="Team 2", side="positive",
                                    line_color="#3498db", fillcolor="#3498db", opacity=0.6))
            fig.update_layout(title="Score Violin Plot", height=400)
            st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════
# PAGE 3 — TEAM ANALYTICS
# ═══════════════════════════════════════════════════════
elif page == "🏆 Team Analytics":
    st.header("🏆 Team Analytics")
    tab1, tab2, tab3 = st.tabs(["🏆 Team Wins", "🏟️ Venue Analysis", "🎲 Toss Impact"])

    with tab1:
        wins = df["match_winner"].value_counts().reset_index()
        wins.columns = ["Team","Wins"]
        c1,c2 = st.columns([2,1])
        with c1:
            fig = px.bar(wins, x="Wins", y="Team", orientation="h",
                         title="IPL Team Wins", color="Wins",
                         color_continuous_scale="Viridis", text="Wins")
            fig.update_traces(textposition="outside")
            fig.update_layout(yaxis=dict(categoryorder="total ascending"),
                              showlegend=False, height=500)
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            st.subheader("🥇 Top 5 Teams")
            medals = ["🥇","🥈","🥉","4️⃣","5️⃣"]
            for i,(_, row) in enumerate(wins.head(5).iterrows()):
                st.metric(f"{medals[i]} {row['Team']}", int(row['Wins']))

    with tab2:
        venue_data = df["venue"].value_counts().reset_index()
        venue_data.columns = ["Venue","Matches"]
        fig = px.bar(venue_data, x="Matches", y="Venue", orientation="h",
                     title="Matches per Venue", color="Matches",
                     color_continuous_scale="teal", text="Matches")
        fig.update_traces(textposition="outside")
        fig.update_layout(yaxis=dict(categoryorder="total ascending"),
                          showlegend=False, height=420)
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        c1,c2 = st.columns(2)
        with c1:
            toss = df["toss_decision"].value_counts().reset_index()
            toss.columns = ["Decision","Count"]
            fig = px.pie(toss, values="Count", names="Decision",
                         title="Toss Decision: Bat vs Field",
                         color_discrete_sequence=["#f39c12","#27ae60"], hole=0.4)
            fig.update_traces(textinfo="percent+label")
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            tw = (df["toss_winner"]==df["match_winner"]).value_counts().reset_index()
            tw.columns = ["Result","Count"]
            tw["Result"] = tw["Result"].map({True:"Toss Winner Won", False:"Toss Winner Lost"})
            fig = px.pie(tw, values="Count", names="Result",
                         title="Toss Winner = Match Winner?",
                         color_discrete_sequence=["#2ecc71","#e74c3c"], hole=0.4)
            fig.update_traces(textinfo="percent+label")
            st.plotly_chart(fig, use_container_width=True)
        tc = df["toss_decision"].value_counts()
        c1,c2 = st.columns(2)
        c1.metric("Bat Choice %",   f"{tc.get('bat',0)/len(df)*100:.1f}%")
        c2.metric("Field Choice %", f"{tc.get('field',0)/len(df)*100:.1f}%")


# ═══════════════════════════════════════════════════════
# PAGE 4 — PLAYER INSIGHTS
# ═══════════════════════════════════════════════════════
elif page == "👥 Player Insights":
    st.header("👥 Player Insights")
    tab1, tab2, tab3 = st.tabs(["🏏 Batting", "🎯 Bowling", "🔄 Comparison"])

    with tab1:
        top_n = st.slider("Top N batsmen:", 5, 20, 8)
        top_bat = batting.head(top_n)
        c1,c2 = st.columns(2)
        with c1:
            fig = px.bar(top_bat, x="batsman", y="total_runs",
                         title=f"Top {top_n} Batsmen — Total Runs",
                         color="total_runs", color_continuous_scale="reds",
                         text="total_runs")
            fig.update_traces(textposition="outside")
            fig.update_layout(xaxis_tickangle=-35, showlegend=False, height=400)
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            fig = px.scatter(top_bat, x="avg_runs", y="strike_rate",
                             size="total_sixes", color="total_runs",
                             hover_name="batsman", text="batsman",
                             title="Avg Runs vs Strike Rate (bubble = Sixes)",
                             color_continuous_scale="YlOrRd")
            fig.update_traces(textposition="top center", textfont_size=9)
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        st.dataframe(
            batting.head(top_n)[["batsman","total_runs","avg_runs","strike_rate","total_fours","total_sixes","matches"]]
            .rename(columns={"batsman":"Player","total_runs":"Runs","avg_runs":"Avg",
                             "strike_rate":"SR","total_fours":"4s","total_sixes":"6s","matches":"Inn"})
            .style.background_gradient(cmap="Reds", subset=["Runs"]),
            use_container_width=True, hide_index=True
        )

    with tab2:
        top_n = st.slider("Top N bowlers:", 5, 15, 8, key="bowl_n")
        top_bowl = bowling.head(top_n)
        c1,c2 = st.columns(2)
        with c1:
            fig = px.bar(top_bowl, x="total_wickets", y="bowler", orientation="h",
                         title=f"Top {top_n} Bowlers — Wickets",
                         color="total_wickets", color_continuous_scale="blues",
                         text="total_wickets")
            fig.update_traces(textposition="outside")
            fig.update_layout(yaxis=dict(categoryorder="total ascending"),
                              showlegend=False, height=400)
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            fig = px.bar(top_bowl, x="bowler", y="economy",
                         title="Economy Rates (Lower = Better)",
                         color="economy", color_continuous_scale="RdYlGn_r",
                         text=top_bowl["economy"].round(2))
            fig.update_traces(textposition="outside")
            fig.update_layout(xaxis_tickangle=-35, showlegend=False, height=400)
            st.plotly_chart(fig, use_container_width=True)
        st.dataframe(
            bowling.head(top_n)[["bowler","total_wickets","economy","total_runs_conceded","overs","matches"]]
            .rename(columns={"bowler":"Player","total_wickets":"Wkts","economy":"Eco",
                             "total_runs_conceded":"Runs","overs":"Overs","matches":"Inn"})
            .style.background_gradient(cmap="Blues", subset=["Wkts"]),
            use_container_width=True, hide_index=True
        )

    with tab3:
        st.subheader("🔄 Head-to-Head Player Comparison")
        all_players = sorted(df["batsman"].unique())
        c1,c2 = st.columns(2)
        p1 = c1.selectbox("Player 1:", all_players, index=0)
        p2 = c2.selectbox("Player 2:", all_players, index=1)
        s1 = df[df["batsman"]==p1][["runs","fours","sixes"]].sum()
        s2 = df[df["batsman"]==p2][["runs","fours","sixes"]].sum()
        comp = pd.DataFrame({
            "Stat": ["Total Runs","Fours","Sixes"],
            p1: [int(s1["runs"]), int(s1["fours"]), int(s1["sixes"])],
            p2: [int(s2["runs"]), int(s2["fours"]), int(s2["sixes"])],
        })
        fig = go.Figure()
        fig.add_trace(go.Bar(name=p1, x=comp["Stat"], y=comp[p1], marker_color="#e74c3c",
                             text=comp[p1], textposition="auto"))
        fig.add_trace(go.Bar(name=p2, x=comp["Stat"], y=comp[p2], marker_color="#3498db",
                             text=comp[p2], textposition="auto"))
        fig.update_layout(barmode="group", title=f"{p1} vs {p2}", height=420)
        st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════
# PAGE 5 — SCORE PREDICTION
# ═══════════════════════════════════════════════════════
elif page == "🎯 Score Prediction":
    st.header("🎯 Score Prediction — Linear Regression")
    st.info("🤖 **Model:** Linear Regression  |  **Features:** Fours, Sixes, Balls Faced, Overs Bowled")

    with st.spinner("🧠 Training model..."):
        _, lr, _, _, _, _, lr_mae, lr_r2, _, Xste, yste, lr_pred, _ = train_models(df)

    c1,c2,c3 = st.columns(3)
    c1.metric("MAE",      f"{lr_mae:.1f} runs")
    c2.metric("R² Score", f"{lr_r2:.3f}")
    c3.metric("Model",    "Linear Regression")

    st.markdown("---")
    st.subheader("🔮 Try a Prediction")
    col1,col2,col3,col4 = st.columns(4)
    fours = col1.number_input("🏏 Fours",        0, 15,  5)
    sixes = col2.number_input("💥 Sixes",        0, 10,  2)
    balls = col3.number_input("🎯 Balls Faced",  1, 120, 50)
    overs = col4.number_input("⏱️ Overs Bowled", 0.0, 20.0, 4.0, 0.1)

    if st.button("🔮 Predict Score!", type="primary", use_container_width=True):
        pred = lr.predict([[fours, sixes, balls, overs]])[0]
        st.markdown(f"""
        <div style="background:linear-gradient(135deg,#667eea,#764ba2);
             padding:30px;border-radius:15px;text-align:center;color:white">
            <h3>🎯 Predicted Score</h3>
            <h1 style="margin:0;font-size:60px">{int(pred)}</h1>
            <p>Estimated First Innings Runs</p>
        </div>""", unsafe_allow_html=True)
        c1,c2,c3 = st.columns(3)
        if pred >= 180:   c1.success("🔥 High Scoring Match!")
        elif pred >= 150: c1.info("✅ Good Scoring Match")
        else:             c1.warning("⚠️ Low Scoring Match")
        c2.metric("Est. Run Rate", f"{(balls/6/overs if overs>0 else 0):.2f}")
        c3.metric("Boundary %",   f"{(fours*4+sixes*6)/pred*100:.1f}%")

    st.markdown("---")
    c1,c2 = st.columns(2)
    with c1:
        pred_df = pd.DataFrame({"Actual": yste.values, "Predicted": lr_pred})
        fig = px.scatter(pred_df, x="Actual", y="Predicted",
                         title=f"Actual vs Predicted (R²={lr_r2:.3f})",
                         opacity=0.6, color_discrete_sequence=["#e74c3c"])
        mn,mx = pred_df["Actual"].min(), pred_df["Actual"].max()
        fig.add_trace(go.Scatter(x=[mn,mx],y=[mn,mx],mode="lines",
                                 line=dict(color="blue",dash="dash"),name="Perfect Fit"))
        fig.update_layout(height=380)
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        res = yste.values - lr_pred
        fig = px.histogram(x=res, nbins=30, title="Residuals Distribution",
                           color_discrete_sequence=["#3498db"])
        fig.add_vline(x=0, line_dash="dash", line_color="red")
        fig.update_layout(xaxis_title="Residual", height=380)
        st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════
# PAGE 6 — WINNER PREDICTION
# ═══════════════════════════════════════════════════════
elif page == "🏅 Winner Prediction":
    st.header("🏅 Match Winner Prediction — Random Forest")
    st.info("🤖 **Model:** Random Forest (100 trees)  |  **Features:** Teams, Venue, Toss, Scores")

    with st.spinner("🧠 Training model..."):
        rf, _, le_team, le_venue, le_winner, rf_acc, _, _, feats, _, _, _, df2 = train_models(df)

    c1,c2,c3 = st.columns(3)
    c1.metric("Accuracy",  f"{rf_acc*100:.1f}%")
    c2.metric("Trees",     "100")
    c3.metric("Algorithm", "Random Forest")

    st.markdown("---")
    teams  = sorted(df["team1"].unique())
    venues = sorted(df["venue"].unique())

    col1,col2,col3 = st.columns(3)
    team1 = col1.selectbox("🔵 Team 1", teams)
    team2 = col2.selectbox("🔴 Team 2", [t for t in teams if t != team1])
    venue = col3.selectbox("🏟️ Venue",  venues)

    col1,col2,col3 = st.columns(3)
    toss_winner   = col1.selectbox("🎲 Toss Winner",   [team1, team2])
    toss_decision = col2.selectbox("🏏 Toss Decision", ["bat","field"])
    t1_score      = col3.number_input("📊 Team 1 Score", 50, 300, 170)

    t2_score = st.slider("📊 Team 2 Score (if chasing)", 50, 300, 160)

    if st.button("⚡ Predict Winner!", type="primary", use_container_width=True):
        try:
            known = set(le_team.classes_)
            t1e = le_team.transform([team1 if team1 in known else "Unknown"])[0]
            t2e = le_team.transform([team2 if team2 in known else "Unknown"])[0]
            twe = le_team.transform([toss_winner if toss_winner in known else "Unknown"])[0]
            ve  = le_venue.transform([venue])[0] if venue in le_venue.classes_ else 0

            X_pred = pd.DataFrame([{
                "team1_enc": t1e, "team2_enc": t2e, "venue_enc": ve,
                "toss_winner_enc": twe,
                "toss_decision_enc": 1 if toss_decision=="bat" else 0,
                "team1_score": t1_score, "team2_score": t2_score,
            }])
            pred_enc  = rf.predict(X_pred)[0]
            pred_prob = rf.predict_proba(X_pred)[0]
            winner    = le_winner.inverse_transform([pred_enc])[0]
            confidence= max(pred_prob) * 100

            st.markdown(f"""
            <div style="background:linear-gradient(135deg,#f093fb,#f5576c);
                 padding:30px;border-radius:15px;text-align:center;color:white">
                <h3>🏆 Predicted Winner</h3>
                <h1 style="margin:0;font-size:50px">{winner}</h1>
                <p style="font-size:16px">Confidence: {confidence:.1f}%</p>
            </div>""", unsafe_allow_html=True)

            teams_list = [team1, team2]
            probs = []
            for t in teams_list:
                if t in le_winner.classes_:
                    idx = list(le_winner.classes_).index(t)
                    probs.append(pred_prob[idx]*100 if idx < len(pred_prob) else 0)
                else:
                    probs.append(0)

            fig = go.Figure(go.Bar(
                x=probs, y=teams_list, orientation="h",
                marker_color=["#e74c3c" if t==winner else "#3498db" for t in teams_list],
                text=[f"{p:.1f}%" for p in probs], textposition="inside",
            ))
            fig.update_layout(title="Win Probability", xaxis_title="Probability %",
                              height=200, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

            c1,c2,c3 = st.columns(3)
            c1.metric("Score Diff", f"{abs(t1_score-t2_score)} runs")
            c2.metric("Model Acc",  f"{rf_acc*100:.1f}%")
            c3.metric("Confidence", f"{confidence:.1f}%")

        except Exception as e:
            st.error(f"❌ Error: {e}")


# ═══════════════════════════════════════════════════════
# PAGE 7 — ADVANCED ANALYSIS
# ═══════════════════════════════════════════════════════
elif page == "📈 Advanced Analysis":
    st.header("📈 Advanced Analysis")
    tab1, tab2, tab3 = st.tabs(["🔥 Correlation", "⏰ Temporal Trends", "📊 Statistics"])

    with tab1:
        numeric_cols = ["team1_score","team2_score","runs","wickets","balls_faced","fours","sixes"]
        corr = df[numeric_cols].corr()
        fig = go.Figure(go.Heatmap(
            z=corr.values, x=corr.columns, y=corr.columns,
            colorscale="RdBu", zmid=0,
            text=corr.values.round(2), texttemplate="%{text}", textfont={"size":10}
        ))
        fig.update_layout(title="Feature Correlation Heatmap", height=500)
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        c1,c2 = st.columns(2)
        with c1:
            s_avg = df.groupby("season")["team1_score"].mean().reset_index()
            s_avg.columns = ["Season","Avg Score"]
            fig = px.area(s_avg, x="Season", y="Avg Score", markers=True,
                          title="Average Score Trend", color_discrete_sequence=["#8e44ad"])
            fig.update_layout(height=380)
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            s_cnt = df.groupby("season").size().reset_index(name="Matches")
            fig = px.bar(s_cnt, x="season", y="Matches", text="Matches",
                         title="Matches per Season",
                         color="Matches", color_continuous_scale="blues")
            fig.update_traces(textposition="outside")
            fig.update_layout(showlegend=False, height=380)
            st.plotly_chart(fig, use_container_width=True)

        with st.spinner("🧠 Training RF for feature importance..."):
            rf2, _, _, _, _, _, _, _, feats2, _, _, _, _ = train_models(df)
        imp = pd.DataFrame({"Feature": feats2, "Importance": rf2.feature_importances_})
        imp = imp.sort_values("Importance", ascending=True)
        fig = px.bar(imp, x="Importance", y="Feature", orientation="h",
                     title="RF Feature Importances",
                     color="Importance", color_continuous_scale="viridis",
                     text=imp["Importance"].round(3))
        fig.update_traces(textposition="outside")
        fig.update_layout(showlegend=False, height=350)
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        c1,c2 = st.columns(2)
        with c1:
            st.markdown("### 📊 Score Statistics")
            stats = {
                "Min Score":    df["team1_score"].min(),
                "Max Score":    df["team1_score"].max(),
                "Median Score": df["team1_score"].median(),
                "Std Dev":      round(df["team1_score"].std(), 2),
                "Mean Score":   round(df["team1_score"].mean(), 1),
            }
            for k,v in stats.items():
                st.write(f"**{k}:** {v}")
        with c2:
            st.markdown("### 🏏 Player Statistics")
            p_stats = {
                "Avg Runs/Match":  round(df["runs"].mean(), 1),
                "Max Runs":        df["runs"].max(),
                "Avg Wickets":     round(df["wickets"].mean(), 2),
                "Max Wickets":     df["wickets"].max(),
                "Total Sixes":     int(df["sixes"].sum()),
                "Total Fours":     int(df["fours"].sum()),
            }
            for k,v in p_stats.items():
                st.write(f"**{k}:** {v}")

# ─────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align:center;color:#888;font-size:12px">
    🏏 IPL Data Science Dashboard | Built with Streamlit & Plotly | Real-time Analytics
</div>
""", unsafe_allow_html=True)