"""
models/visualizer.py — Chart generation utilities for Cricket AI System

Uses Plotly for interactive charts (compatible with Streamlit).
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from data.loader import (
    load_matches,
    load_players,
    get_year_wise_wins,
    get_team_comparison,
    get_team_stats_by_year,
)

# ─── Color Palette ────────────────────────────────────────────────────────────
TEAM_COLORS = {
    "India": "#0052A5",
    "Australia": "#FFD700",
    "England": "#1E3A6E",
    "Pakistan": "#01411C",
    "South Africa": "#007A4D",
    "New Zealand": "#000000",
    "West Indies": "#7B1818",
    "Bangladesh": "#006A4E",
    "Sri Lanka": "#003087",
    "Zimbabwe": "#C8102E",
}


def plot_wins_per_year(selected_teams: list = None) -> go.Figure:
    """
    Bar chart: wins per year, grouped by team.
    """
    stats = get_team_stats_by_year()
    df = pd.DataFrame(stats)

    if selected_teams:
        df = df[df["team"].isin(selected_teams)]

    # Top 6 teams by total wins
    if not selected_teams:
        top_teams = df.groupby("team")["wins"].sum().nlargest(6).index.tolist()
        df = df[df["team"].isin(top_teams)]

    fig = px.bar(
        df,
        x="year",
        y="wins",
        color="team",
        barmode="group",
        title="🏆 Wins Per Year by Team",
        labels={"wins": "Number of Wins", "year": "Year", "team": "Team"},
        color_discrete_map=TEAM_COLORS,
        template="plotly_dark",
        height=450,
    )
    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="white"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis=dict(tickmode="linear"),
    )
    return fig


def plot_player_performance(top_n: int = 10, category: str = "runs") -> go.Figure:
    """
    Horizontal bar chart: top players by runs or wickets.
    category: 'runs' or 'wickets'
    """
    df = load_players()
    df = df.sort_values(category, ascending=False).head(top_n)
    df = df.sort_values(category, ascending=True)  # for horizontal bar

    label_map = {"runs": "Runs Scored", "wickets": "Wickets Taken"}
    title_map = {"runs": "🏏 Top Run Scorers", "wickets": "🎳 Top Wicket Takers"}

    colors = [TEAM_COLORS.get(team, "#6C63FF") for team in df["team"]]

    fig = go.Figure(go.Bar(
        x=df[category],
        y=df["name"],
        orientation="h",
        marker_color=colors,
        text=df[category],
        textposition="outside",
        hovertemplate="<b>%{y}</b><br>" + label_map[category] + ": %{x}<extra></extra>"
    ))

    fig.update_layout(
        title=title_map[category],
        xaxis_title=label_map[category],
        yaxis_title="Player",
        template="plotly_dark",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="white"),
        height=500,
        margin=dict(l=150),
    )
    return fig


def plot_team_comparison(team1: str = "India", team2: str = "Australia") -> go.Figure:
    """
    Grouped bar chart: head-to-head win/loss per year between two teams.
    """
    h2h = get_team_comparison(team1, team2)
    matches = pd.DataFrame(h2h["matches"])

    if matches.empty:
        fig = go.Figure()
        fig.update_layout(title=f"No head-to-head data for {team1} vs {team2}")
        return fig

    matches["date"] = pd.to_datetime(matches["date"])
    matches["year"] = matches["date"].dt.year
    matches["team1_won"] = (matches["winner"] == team1).astype(int)
    matches["team2_won"] = (matches["winner"] == team2).astype(int)

    yearly = matches.groupby("year")[["team1_won", "team2_won"]].sum().reset_index()
    yearly.columns = ["year", team1, team2]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=yearly["year"], y=yearly[team1],
        name=team1,
        marker_color=TEAM_COLORS.get(team1, "#6C63FF"),
    ))
    fig.add_trace(go.Bar(
        x=yearly["year"], y=yearly[team2],
        name=team2,
        marker_color=TEAM_COLORS.get(team2, "#FF6B6B"),
    ))

    fig.update_layout(
        title=f"⚔️ {team1} vs {team2} — Head-to-Head Wins Per Year",
        barmode="group",
        xaxis_title="Year",
        yaxis_title="Wins",
        template="plotly_dark",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="white"),
        height=400,
    )
    return fig


def plot_win_percentage_pie(year: int = None) -> go.Figure:
    """
    Pie chart showing overall or year-specific win percentage per team.
    """
    df = load_matches()
    if year:
        df = df[df["year"] == year]

    wins = df["winner"].value_counts().reset_index()
    wins.columns = ["team", "wins"]

    colors = [TEAM_COLORS.get(team, "#6C63FF") for team in wins["team"]]
    title = f"🥧 Win Distribution {year}" if year else "🥧 Overall Win Distribution"

    fig = go.Figure(go.Pie(
        labels=wins["team"],
        values=wins["wins"],
        marker_colors=colors,
        hovertemplate="<b>%{label}</b><br>Wins: %{value}<br>Share: %{percent}<extra></extra>",
        textinfo="label+percent",
    ))
    fig.update_layout(
        title=title,
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="white"),
        height=400,
    )
    return fig


def plot_toss_win_impact() -> go.Figure:
    """
    Analysis of whether winning the toss helps win the match.
    """
    df = load_matches()
    df["toss_helped"] = df["toss_winner"] == df["winner"]
    impact = df["toss_helped"].value_counts().reset_index()
    impact.columns = ["toss_helped", "count"]
    impact["label"] = impact["toss_helped"].map({True: "Toss Winner Won", False: "Toss Winner Lost"})

    fig = go.Figure(go.Bar(
        x=impact["label"],
        y=impact["count"],
        marker_color=["#00C9A7", "#FF6B6B"],
        text=impact["count"],
        textposition="outside"
    ))
    fig.update_layout(
        title="🪙 Toss Win Impact on Match Result",
        yaxis_title="Number of Matches",
        template="plotly_dark",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="white"),
        height=350,
    )
    return fig


def plot_matches_per_venue(top_n: int = 8) -> go.Figure:
    """Bar chart of matches played per venue."""
    df = load_matches()
    venue_counts = df["venue"].value_counts().head(top_n).reset_index()
    venue_counts.columns = ["venue", "matches"]
    venue_counts = venue_counts.sort_values("matches")

    # Shorten long venue names
    venue_counts["venue_short"] = venue_counts["venue"].apply(
        lambda v: v[:30] + "..." if len(v) > 30 else v
    )

    fig = go.Figure(go.Bar(
        x=venue_counts["matches"],
        y=venue_counts["venue_short"],
        orientation="h",
        marker_color="#6C63FF",
        text=venue_counts["matches"],
        textposition="outside"
    ))
    fig.update_layout(
        title="🏟️ Matches Per Venue (Top 8)",
        xaxis_title="Number of Matches",
        template="plotly_dark",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="white"),
        height=400,
        margin=dict(l=200),
    )
    return fig


if __name__ == "__main__":
    # Quick test — saves charts as HTML
    import webbrowser

    charts = [
        ("wins_per_year.html", plot_wins_per_year()),
        ("top_batsmen.html", plot_player_performance(category="runs")),
        ("top_bowlers.html", plot_player_performance(category="wickets")),
        ("india_vs_australia.html", plot_team_comparison("India", "Australia")),
        ("win_pie.html", plot_win_percentage_pie()),
        ("toss_impact.html", plot_toss_win_impact()),
    ]
    for filename, fig in charts:
        fig.write_html(f"/tmp/{filename}")
        print(f"Saved: /tmp/{filename}")
