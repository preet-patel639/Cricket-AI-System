"""
frontend/app.py — Streamlit Dashboard for Cricket AI System

Tabs:
  1. 🏏 Matches     — filterable match table
  2. 👤 Players     — player stats + top performers
  3. 📊 Analytics   — interactive Plotly charts
  4. 🤖 Chatbot     — AI chat UI with history
  5. 🎙️ Voice       — voice query button + transcript
  6. 🔮 Predict     — match winner prediction form
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import pandas as pd
import subprocess
import json

from data.loader import (
    load_matches,
    load_players,
    get_year_wise_wins,
    get_player_summary,
    get_team_comparison,
    get_latest_matches,
    search_team_history,
    get_team_stats_by_year,
)
from models.chatbot import Chatbot
from models.predictor import MatchPredictor
from models.visualizer import (
    plot_wins_per_year,
    plot_player_performance,
    plot_team_comparison,
    plot_win_percentage_pie,
    plot_toss_win_impact,
    plot_matches_per_venue,
)

# ─── Page Configuration ───────────────────────────────────────────────────────
st.set_page_config(
    page_title="Cricket AI System",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;800&display=swap');

  html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
  }

  /* Dark gradient background */
  .stApp {
    background: linear-gradient(135deg, #0a0e1a 0%, #111827 50%, #0d1b2a 100%);
    color: #e2e8f0;
  }

  /* Hero header */
  .hero-header {
    background: linear-gradient(135deg, #1a56db 0%, #7c3aed 50%, #db2777 100%);
    border-radius: 16px;
    padding: 32px 40px;
    margin-bottom: 24px;
    text-align: center;
    box-shadow: 0 20px 40px rgba(26, 86, 219, 0.3);
  }
  .hero-header h1 {
    font-size: 2.8rem;
    font-weight: 800;
    color: white;
    margin: 0;
    letter-spacing: -1px;
  }
  .hero-header p {
    color: rgba(255,255,255,0.85);
    font-size: 1.1rem;
    margin-top: 8px;
  }

  /* Metric cards */
  .metric-card {
    background: linear-gradient(135deg, #1e293b, #1a1f2e);
    border: 1px solid rgba(99, 102, 241, 0.3);
    border-radius: 12px;
    padding: 20px;
    text-align: center;
    margin-bottom: 12px;
    box-shadow: 0 4px 12px rgba(0,0,0,0.3);
    transition: transform 0.2s;
  }
  .metric-card:hover { transform: translateY(-2px); }
  .metric-value {
    font-size: 2.2rem;
    font-weight: 800;
    background: linear-gradient(135deg, #6366f1, #8b5cf6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
  }
  .metric-label {
    color: #94a3b8;
    font-size: 0.85rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
  }

  /* Chatbot bubbles */
  .chat-user {
    background: linear-gradient(135deg, #1a56db, #7c3aed);
    color: white;
    border-radius: 18px 18px 4px 18px;
    padding: 12px 16px;
    margin: 8px 0;
    max-width: 80%;
    margin-left: auto;
    box-shadow: 0 4px 12px rgba(26, 86, 219, 0.25);
  }
  .chat-assistant {
    background: linear-gradient(135deg, #1e293b, #172030);
    border: 1px solid rgba(99, 102, 241, 0.2);
    color: #e2e8f0;
    border-radius: 18px 18px 18px 4px;
    padding: 12px 16px;
    margin: 8px 0;
    max-width: 85%;
    box-shadow: 0 4px 12px rgba(0,0,0,0.2);
  }

  /* Sidebar */
  .css-1d391kg { background: #111827; }

  /* Tab styling */
  .stTabs [data-baseweb="tab-list"] {
    background: #1e293b;
    border-radius: 12px;
    padding: 4px;
    gap: 4px;
  }
  .stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    color: #94a3b8;
    font-weight: 600;
  }
  .stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #1a56db, #7c3aed) !important;
    color: white !important;
  }

  /* Buttons */
  .stButton > button {
    background: linear-gradient(135deg, #1a56db, #7c3aed);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 600;
    padding: 0.5rem 1.5rem;
    transition: all 0.2s;
    box-shadow: 0 4px 12px rgba(26, 86, 219, 0.3);
  }
  .stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 6px 20px rgba(26, 86, 219, 0.4);
  }

  /* DataFrames */
  .stDataFrame { border-radius: 12px; overflow: hidden; }

  /* Prediction result */
  .prediction-winner {
    background: linear-gradient(135deg, #059669, #10b981);
    border-radius: 14px;
    padding: 24px;
    text-align: center;
    color: white;
    font-size: 1.5rem;
    font-weight: 800;
    margin: 16px 0;
    box-shadow: 0 8px 24px rgba(5, 150, 105, 0.3);
  }

  /* Section headers */
  .section-header {
    font-size: 1.4rem;
    font-weight: 700;
    background: linear-gradient(135deg, #6366f1, #8b5cf6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 16px;
  }

  /* Voice section */
  .voice-panel {
    background: linear-gradient(135deg, #1e293b, #172030);
    border: 1px solid rgba(99, 102, 241, 0.3);
    border-radius: 16px;
    padding: 30px;
    text-align: center;
  }

  /* Hide Streamlit branding */
  #MainMenu { visibility: hidden; }
  footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ─── Session State Init ───────────────────────────────────────────────────────
if "chatbot" not in st.session_state:
    st.session_state.chatbot = Chatbot()
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "predictor" not in st.session_state:
    pred = MatchPredictor()
    pred.train()
    st.session_state.predictor = pred


# ─── Hero Header ──────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-header">
  <h1>🏏 Cricket AI System</h1>
  <p>Real-time analytics · AI Chatbot · Voice Assistant · Match Prediction</p>
</div>
""", unsafe_allow_html=True)


# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🏏 Cricket AI")
    st.markdown("---")

    # Quick stats in sidebar
    matches_df = load_matches()
    players_df = load_players()

    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{len(matches_df)}</div>
        <div class="metric-label">Total Matches</div>
    </div>
    <div class="metric-card">
        <div class="metric-value">{len(players_df)}</div>
        <div class="metric-label">Players Tracked</div>
    </div>
    <div class="metric-card">
        <div class="metric-value">{matches_df['year'].nunique()}</div>
        <div class="metric-label">Seasons</div>
    </div>
    <div class="metric-card">
        <div class="metric-value">{matches_df['winner'].nunique()}</div>
        <div class="metric-label">Teams</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 🔴 Latest Match")
    latest = get_latest_matches(1)[0]
    st.info(f"**{latest['team1']}** vs **{latest['team2']}**\n\n"
            f"📅 {latest['date']}\n\n"
            f"🏆 Winner: **{latest['winner']}**\n\n"
            f"🏟️ {latest['venue']}")

    st.markdown("---")
    st.caption("Cricket AI System v1.0 | Python + Streamlit")


# ─── Main Tabs ───────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "🏏 Matches", "👤 Players", "📊 Analytics",
    "🤖 Chatbot", "🎙️ Voice", "🔮 Predict"
])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — MATCHES
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown('<div class="section-header">🏏 Match Records</div>', unsafe_allow_html=True)

    # Filters row
    col1, col2, col3 = st.columns(3)
    with col1:
        all_teams = sorted(set(matches_df["team1"].tolist() + matches_df["team2"].tolist()))
        selected_team = st.selectbox("Filter by Team", ["All Teams"] + all_teams, key="match_team")
    with col2:
        all_years = ["All Years"] + sorted(matches_df["year"].unique().tolist(), reverse=True)
        selected_year = st.selectbox("Filter by Year", all_years, key="match_year")
    with col3:
        all_winners = ["All Winners"] + sorted(matches_df["winner"].unique().tolist())
        selected_winner = st.selectbox("Filter by Winner", all_winners, key="match_winner")

    filtered = matches_df.copy()
    filtered["date"] = filtered["date"].astype(str)

    if selected_team != "All Teams":
        filtered = filtered[(filtered["team1"] == selected_team) | (filtered["team2"] == selected_team)]
    if selected_year != "All Years":
        filtered = filtered[filtered["year"] == int(selected_year)]
    if selected_winner != "All Winners":
        filtered = filtered[filtered["winner"] == selected_winner]

    st.markdown(f"**{len(filtered)} match(es)**")
    st.dataframe(
        filtered[["match_id", "team1", "team2", "date", "year", "venue", "winner", "toss_winner", "toss_decision"]],
        use_container_width=True,
        hide_index=True,
    )

    # Summary metrics
    st.markdown("---")
    st.markdown("### 📊 Quick Stats")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Total Matches", len(filtered))
    with c2:
        top_winner = filtered["winner"].value_counts().index[0] if len(filtered) > 0 else "N/A"
        st.metric("Most Wins", top_winner)
    with c3:
        top_venue = filtered["venue"].value_counts().index[0] if len(filtered) > 0 else "N/A"
        short_venue = top_venue[:20] + "..." if len(top_venue) > 20 else top_venue
        st.metric("Top Venue", short_venue)
    with c4:
        bat_wins = (filtered["toss_decision"] == "bat").sum() if len(filtered) > 0 else 0
        st.metric("Bat First Wins", bat_wins)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — PLAYERS
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown('<div class="section-header">👤 Player Statistics</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        all_p_teams = ["All Teams"] + sorted(players_df["team"].unique().tolist())
        selected_p_team = st.selectbox("Filter by Team", all_p_teams, key="player_team")
    with col2:
        all_roles = ["All Roles"] + sorted(players_df["role"].unique().tolist())
        selected_role = st.selectbox("Filter by Role", all_roles, key="player_role")

    filtered_p = players_df.copy()
    if selected_p_team != "All Teams":
        filtered_p = filtered_p[filtered_p["team"] == selected_p_team]
    if selected_role != "All Roles":
        filtered_p = filtered_p[filtered_p["role"].str.contains(selected_role, case=False, na=False)]

    st.markdown(f"**{len(filtered_p)} player(s)**")
    st.dataframe(
        filtered_p[["name", "team", "role", "matches_played", "runs", "wickets", "average", "strike_rate"]],
        use_container_width=True,
        hide_index=True,
    )

    # Top performers
    st.markdown("---")
    st.markdown("### 🏆 Top Performers")
    summary = get_player_summary()

    p1, p2, p3 = st.columns(3)
    with p1:
        st.markdown("#### 🏏 Top Run Scorers")
        for i, p in enumerate(summary["top_batsmen"][:5], 1):
            st.markdown(f"**{i}. {p['name']}** ({p['team']}) — {p['runs']} runs")
    with p2:
        st.markdown("#### 🎳 Top Wicket Takers")
        for i, p in enumerate(summary["top_bowlers"][:5], 1):
            st.markdown(f"**{i}. {p['name']}** ({p['team']}) — {p['wickets']} wickets")
    with p3:
        st.markdown("#### 🌟 Top All-Rounders")
        for i, p in enumerate(summary["top_allrounders"][:5], 1):
            st.markdown(f"**{i}. {p['name']}** ({p['team']}) — {p['runs']} runs, {p['wickets']} wkts")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — ANALYTICS
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown('<div class="section-header">📊 Analytics & Visualizations</div>', unsafe_allow_html=True)

    # ── Wins Per Year ──
    st.markdown("#### 🏆 Wins Per Year")
    all_teams = sorted(set(matches_df["team1"].tolist() + matches_df["team2"].tolist()))
    selected_chart_teams = st.multiselect(
        "Select Teams to Display",
        options=all_teams,
        default=["India", "Australia", "England", "Pakistan"],
        key="chart_teams"
    )
    st.plotly_chart(
        plot_wins_per_year(selected_chart_teams if selected_chart_teams else None),
        use_container_width=True
    )

    st.markdown("---")

    # ── Player Performance ──
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### 🏏 Top Batsmen")
        st.plotly_chart(plot_player_performance(top_n=8, category="runs"), use_container_width=True)
    with col_b:
        st.markdown("#### 🎳 Top Bowlers")
        st.plotly_chart(plot_player_performance(top_n=8, category="wickets"), use_container_width=True)

    st.markdown("---")

    # ── Head to Head ──
    st.markdown("#### ⚔️ Head-to-Head Comparison")
    h2h_col1, h2h_col2 = st.columns(2)
    with h2h_col1:
        h2h_t1 = st.selectbox("Team 1", all_teams, index=all_teams.index("India"), key="h2h_t1")
    with h2h_col2:
        remaining = [t for t in all_teams if t != h2h_t1]
        h2h_t2 = st.selectbox("Team 2", remaining, index=remaining.index("Australia") if "Australia" in remaining else 0, key="h2h_t2")

    st.plotly_chart(plot_team_comparison(h2h_t1, h2h_t2), use_container_width=True)

    st.markdown("---")

    # ── Misc Charts ──
    col_c, col_d = st.columns(2)
    with col_c:
        st.markdown("#### 🥧 Win Distribution")
        year_filter = st.selectbox(
            "Year",
            ["All Time"] + sorted(matches_df["year"].unique().tolist(), reverse=True),
            key="pie_year"
        )
        yr = None if year_filter == "All Time" else int(year_filter)
        st.plotly_chart(plot_win_percentage_pie(yr), use_container_width=True)
    with col_d:
        st.markdown("#### 🪙 Toss Impact")
        st.plotly_chart(plot_toss_win_impact(), use_container_width=True)

    st.markdown("---")
    st.markdown("#### 🏟️ Matches Per Venue")
    st.plotly_chart(plot_matches_per_venue(), use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — CHATBOT
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown('<div class="section-header">🤖 Cricket AI Chatbot</div>', unsafe_allow_html=True)
    st.markdown("Ask me anything about cricket matches, players, team stats, and more!")

    # Display chat history
    chat_container = st.container()
    with chat_container:
        if not st.session_state.chat_history:
            st.markdown("""
            <div class="chat-assistant">
            🏏 Hello! I'm your Cricket AI assistant. Here's what you can ask me:<br><br>
            • "Who won most matches in 2023?"<br>
            • "Show India match history"<br>
            • "Top run scorer"<br>
            • "India vs Australia head to head"<br>
            • "Best wicket taker"<br>
            • "Virat Kohli stats"<br>
            • "Latest match"
            </div>
            """, unsafe_allow_html=True)
        else:
            for msg in st.session_state.chat_history:
                if msg["role"] == "user":
                    st.markdown(f'<div class="chat-user">👤 {msg["content"]}</div>', unsafe_allow_html=True)
                else:
                    formatted = msg["content"].replace("\n", "<br>")
                    st.markdown(f'<div class="chat-assistant">🤖 {formatted}</div>', unsafe_allow_html=True)

    st.markdown("")

    # Input area
    input_col, btn_col, clear_col = st.columns([6, 1, 1])
    with input_col:
        user_query = st.text_input(
            "Your message",
            placeholder="Ask about cricket... (e.g. 'Who won most in 2023?')",
            label_visibility="collapsed",
            key="chat_input"
        )
    with btn_col:
        send_btn = st.button("Send 📤", use_container_width=True)
    with clear_col:
        clear_btn = st.button("Clear 🗑️", use_container_width=True)

    # Quick query buttons
    st.markdown("**Quick Questions:**")
    q1, q2, q3, q4 = st.columns(4)
    quick_query = None
    with q1:
        if st.button("Latest match", key="qq1"):
            quick_query = "Latest match"
    with q2:
        if st.button("Top scorer", key="qq2"):
            quick_query = "Top run scorer"
    with q3:
        if st.button("India stats", key="qq3"):
            quick_query = "India stats"
    with q4:
        if st.button("Best bowler", key="qq4"):
            quick_query = "Best bowler"

    # Process input
    query_to_send = quick_query or (user_query if send_btn else None)

    if query_to_send:
        response = st.session_state.chatbot.respond(query_to_send)
        st.session_state.chat_history.append({"role": "user", "content": query_to_send})
        st.session_state.chat_history.append({"role": "assistant", "content": response})
        st.rerun()

    if clear_btn:
        st.session_state.chat_history = []
        st.session_state.chatbot.reset_memory()
        st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 — VOICE
# ══════════════════════════════════════════════════════════════════════════════
with tab5:
    st.markdown('<div class="section-header">🎙️ Voice Assistant</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="voice-panel">
      <div style="font-size: 4rem; margin-bottom: 16px;">🎙️</div>
      <h2 style="color: white; font-weight: 700;">Cricket Voice Assistant</h2>
      <p style="color: #94a3b8; font-size: 1rem;">
        Speak your cricket question out loud and get an instant AI response.<br>
        Requires microphone and internet access.
      </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("")

    # Voice Commands Reference
    col_v1, col_v2 = st.columns(2)
    with col_v1:
        st.markdown("### 🗣️ Voice Commands")
        st.markdown("""
        | Command | Action |
        |---------|--------|
        | "Tell me latest match" | Latest match info |
        | "India stats" | India match history |
        | "Top players" | Best performers |
        | "Who won in 2023?" | Year stats |
        | "India vs Australia" | Head-to-head |
        | "Best bowler" | Top wicket taker |
        """)

    with col_v2:
        st.markdown("### ⚙️ Run Voice Assistant")
        st.markdown("""
        The voice assistant runs as a separate process in your terminal.
        Choose how to launch it:
        """)
        st.code("# Voice mode (requires microphone)\ncd voice\npython voice_assistant.py", language="bash")
        st.code("# Text mode (type queries)\ncd voice\npython voice_assistant.py --text-mode", language="bash")
        st.code("# Single question\npython voice/voice_assistant.py --ask \"Who won most in 2023?\"", language="bash")

    st.markdown("---")

    # Text query through voice assistant pipeline
    st.markdown("### 📝 Try Voice Pipeline (Text Mode)")
    st.markdown("Simulate the voice pipeline by typing your query:")

    v_query = st.text_input("Type your voice command:", placeholder="e.g. 'Tell me the latest match'", key="voice_input")
    v_btn = st.button("🎯 Process Query")

    if v_btn and v_query:
        with st.spinner("Processing..."):
            response = st.session_state.chatbot.respond(v_query)
        st.markdown("**Voice Assistant Response:**")
        st.success(response)
        st.info("💡 In voice mode, this response would be spoken aloud using text-to-speech.")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 6 — PREDICT
# ══════════════════════════════════════════════════════════════════════════════
with tab6:
    st.markdown('<div class="section-header">🔮 Match Winner Prediction</div>', unsafe_allow_html=True)
    st.markdown("Enter match details to predict the likely winner using our ML model.")

    all_teams_sorted = sorted(set(matches_df["team1"].tolist() + matches_df["team2"].tolist()))
    all_venues = sorted(matches_df["venue"].unique().tolist())

    with st.form("prediction_form"):
        col_p1, col_p2 = st.columns(2)
        with col_p1:
            pred_team1 = st.selectbox("Team 1", all_teams_sorted, index=all_teams_sorted.index("India"))
            pred_venue = st.selectbox("Venue", all_venues)
            pred_toss_decision = st.selectbox("Toss Decision", ["bat", "field"])
        with col_p2:
            remaining_teams = [t for t in all_teams_sorted if t != pred_team1]
            pred_team2 = st.selectbox("Team 2", remaining_teams, index=remaining_teams.index("Australia") if "Australia" in remaining_teams else 0)
            pred_toss_winner = st.selectbox("Toss Winner", [pred_team1, pred_team2])

        submitted = st.form_submit_button("🔮 Predict Winner", use_container_width=True)

    if submitted:
        with st.spinner("Running AI prediction..."):
            result = st.session_state.predictor.predict(
                team1=pred_team1,
                team2=pred_team2,
                venue=pred_venue,
                toss_winner=pred_toss_winner,
                toss_decision=pred_toss_decision,
            )

        winner = result.get("predicted_winner", "Unknown")
        confidence = result.get("confidence", 0)

        st.markdown(f"""
        <div class="prediction-winner">
            🏆 Predicted Winner: {winner}<br>
            <span style="font-size: 1rem; font-weight: 400; opacity: 0.9;">Confidence: {confidence}%</span>
        </div>
        """, unsafe_allow_html=True)

        # Win probability bars
        st.markdown("### Win Probabilities")
        probs = result.get("win_probabilities", {})
        if probs:
            col_pb1, col_pb2 = st.columns(2)
            for col_pb, (team, prob) in zip([col_pb1, col_pb2], probs.items()):
                with col_pb:
                    st.markdown(f"**{team}**")
                    st.progress(prob)
                    st.markdown(f"{prob * 100:.1f}%")

        # Head-to-head history
        st.markdown("---")
        st.markdown("### 📚 Historical Head-to-Head")
        h2h = get_team_comparison(pred_team1, pred_team2)
        hcol1, hcol2, hcol3 = st.columns(3)
        with hcol1:
            st.metric("Total Matches", h2h["total_matches"])
        with hcol2:
            st.metric(f"{pred_team1} Wins", h2h.get(f"{pred_team1}_wins", 0))
        with hcol3:
            st.metric(f"{pred_team2} Wins", h2h.get(f"{pred_team2}_wins", 0))

        if h2h.get("matches"):
            h2h_df = pd.DataFrame(h2h["matches"])
            st.dataframe(h2h_df[["date", "venue", "winner"]], use_container_width=True, hide_index=True)
