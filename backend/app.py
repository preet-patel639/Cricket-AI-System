"""
backend/app.py — Flask REST API for Cricket AI System
"""

import sys
import os

# Ensure project root is in path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flask import Flask, request, jsonify
from flask_cors import CORS

from data.loader import (
    load_matches,
    load_players,
    get_year_wise_wins,
    get_player_summary,
    get_team_comparison,
    get_team_stats_by_year,
    get_venue_stats,
    get_latest_matches,
    search_team_history,
)
from models.chatbot import Chatbot
from models.predictor import MatchPredictor
from backend.api_helper import get_live_score_summary

app = Flask(__name__)
CORS(app)  # Allow cross-origin requests (Streamlit, React, etc.)

# Initialize chatbot and predictor once at startup
chatbot = Chatbot()
predictor = MatchPredictor()
predictor.train()


# ─── Health Check ─────────────────────────────────────────────────────────────

@app.route("/", methods=["GET"])
def index():
    return jsonify({
        "status": "Cricket AI System API is running 🏏",
        "endpoints": [
            "/matches", "/players", "/team-stats",
            "/predict", "/chat", "/live-score",
            "/venue-stats", "/latest-matches"
        ]
    })


# ─── Match Endpoints ──────────────────────────────────────────────────────────

@app.route("/matches", methods=["GET"])
def get_matches():
    """Return all matches. Optional filters: team, year, winner."""
    df = load_matches()

    team = request.args.get("team")
    year = request.args.get("year")
    winner = request.args.get("winner")

    if team:
        df = df[(df["team1"] == team) | (df["team2"] == team)]
    if year:
        df = df[df["year"] == int(year)]
    if winner:
        df = df[df["winner"] == winner]

    df["date"] = df["date"].astype(str)
    return jsonify({
        "total": len(df),
        "matches": df.to_dict(orient="records")
    })


@app.route("/latest-matches", methods=["GET"])
def latest_matches():
    """Return the N most recent matches (default 5)."""
    n = int(request.args.get("n", 5))
    return jsonify({"matches": get_latest_matches(n)})


# ─── Player Endpoints ─────────────────────────────────────────────────────────

@app.route("/players", methods=["GET"])
def get_players():
    """Return all player stats. Optional filters: team, role."""
    df = load_players()

    team = request.args.get("team")
    role = request.args.get("role")

    if team:
        df = df[df["team"] == team]
    if role:
        df = df[df["role"].str.contains(role, case=False, na=False)]

    return jsonify({
        "total": len(df),
        "players": df.to_dict(orient="records")
    })


@app.route("/players/summary", methods=["GET"])
def player_summary():
    """Return top batsmen, bowlers, and all-rounders."""
    return jsonify(get_player_summary())


# ─── Team Stats Endpoints ──────────────────────────────────────────────────────

@app.route("/team-stats", methods=["GET"])
def team_stats():
    """Return wins/losses per team per year."""
    return jsonify({
        "stats": get_team_stats_by_year(),
        "year_wise_wins": get_year_wise_wins()
    })


@app.route("/team-comparison", methods=["GET"])
def team_comparison():
    """Head-to-head comparison between two teams."""
    team1 = request.args.get("team1", "India")
    team2 = request.args.get("team2", "Australia")
    return jsonify(get_team_comparison(team1, team2))


@app.route("/team-history", methods=["GET"])
def team_history():
    """All matches for a specific team."""
    team = request.args.get("team", "India")
    matches = search_team_history(team)
    return jsonify({"team": team, "matches": matches, "total": len(matches)})


# ─── Venue Endpoints ──────────────────────────────────────────────────────────

@app.route("/venue-stats", methods=["GET"])
def venue_stats():
    """Return match statistics per venue."""
    return jsonify({"venues": get_venue_stats()})


# ─── AI Chatbot Endpoint ──────────────────────────────────────────────────────

@app.route("/chat", methods=["POST"])
def chat():
    """
    Post a natural language query to the chatbot.
    Request body: { "query": "Who won most matches in 2023?" }
    Response: { "query": "...", "response": "..." }
    """
    body = request.get_json(silent=True) or {}
    query = body.get("query", "").strip()

    if not query:
        return jsonify({"error": "Please provide a 'query' field."}), 400

    response = chatbot.respond(query)
    return jsonify({
        "query": query,
        "response": response,
        "history": chatbot.get_history()
    })


@app.route("/chat/reset", methods=["POST"])
def chat_reset():
    """Clear chatbot conversation memory."""
    chatbot.reset_memory()
    return jsonify({"message": "Chat history cleared."})


# ─── Match Prediction Endpoint ─────────────────────────────────────────────────

@app.route("/predict", methods=["POST"])
def predict():
    """
    Predict the likely winner of a match.
    Request body: {
        "team1": "India",
        "team2": "Australia",
        "venue": "Wankhede Stadium Mumbai",
        "toss_winner": "India",
        "toss_decision": "bat"
    }
    """
    body = request.get_json(silent=True) or {}
    required = ["team1", "team2", "venue", "toss_winner", "toss_decision"]
    missing = [f for f in required if not body.get(f)]

    if missing:
        return jsonify({"error": f"Missing fields: {missing}"}), 400

    result = predictor.predict(
        team1=body["team1"],
        team2=body["team2"],
        venue=body["venue"],
        toss_winner=body["toss_winner"],
        toss_decision=body["toss_decision"]
    )
    return jsonify(result)


# ─── Live Score Endpoint ───────────────────────────────────────────────────────

@app.route("/live-score", methods=["GET"])
def live_score():
    """Return live match scores (requires CRICKET_API_KEY env var)."""
    summary = get_live_score_summary()
    return jsonify({"live_score": summary})


# ─── Entry Point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("🏏 Cricket AI System Backend starting...")
    print("📡 API available at: http://127.0.0.1:5000")
    app.run(host="0.0.0.0", port=5000, debug=True)
