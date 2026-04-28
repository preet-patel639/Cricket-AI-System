"""
data/loader.py — Data loading and processing utilities for Cricket AI System
"""

import os
import pandas as pd
import numpy as np

# Base paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MATCHES_CSV = os.path.join(BASE_DIR, "data", "raw", "matches.csv")
PLAYERS_CSV = os.path.join(BASE_DIR, "data", "raw", "players.csv")


# ─── Loaders ────────────────────────────────────────────────────────────────

def load_matches() -> pd.DataFrame:
    """Load and return the matches DataFrame."""
    df = pd.read_csv(MATCHES_CSV)
    df["date"] = pd.to_datetime(df["date"])
    df["year"] = df["year"].astype(int)
    return df


def load_players() -> pd.DataFrame:
    """Load and return the players DataFrame."""
    df = pd.read_csv(PLAYERS_CSV)
    return df


# ─── Analysis Functions ──────────────────────────────────────────────────────

def get_year_wise_wins() -> dict:
    """
    Returns year-wise win counts per team.
    Output format:
      {
        "India":   {2018: 5, 2019: 6, ...},
        "Australia": {...},
        ...
      }
    """
    df = load_matches()
    pivot = (
        df.groupby(["year", "winner"])
        .size()
        .reset_index(name="wins")
    )

    result = {}
    for team in pivot["winner"].unique():
        team_data = pivot[pivot["winner"] == team].set_index("year")["wins"].to_dict()
        result[team] = {int(k): int(v) for k, v in team_data.items()}

    return result


def get_player_summary() -> dict:
    """
    Returns aggregated player performance summaries.
    Output format:
      {
        "top_batsmen":  [ {name, team, runs, average, strike_rate}, ... ],
        "top_bowlers":  [ {name, team, wickets, average}, ... ],
        "top_allrounders": [ ... ]
      }
    """
    df = load_players()

    # Top batsmen by runs
    batsmen = (
        df[df["runs"] > 500]
        .sort_values("runs", ascending=False)
        .head(10)[["name", "team", "matches_played", "runs", "average", "strike_rate"]]
        .to_dict(orient="records")
    )

    # Top bowlers by wickets
    bowlers = (
        df[df["wickets"] > 50]
        .sort_values("wickets", ascending=False)
        .head(10)[["name", "team", "matches_played", "wickets", "average"]]
        .to_dict(orient="records")
    )

    # All-rounders: significant both runs and wickets
    allrounders = (
        df[(df["runs"] > 1000) & (df["wickets"] > 50)]
        .sort_values("runs", ascending=False)
        .head(10)[["name", "team", "matches_played", "runs", "wickets"]]
        .to_dict(orient="records")
    )

    return {
        "top_batsmen": batsmen,
        "top_bowlers": bowlers,
        "top_allrounders": allrounders
    }


def get_team_comparison(team1: str, team2: str) -> dict:
    """
    Returns head-to-head statistics between two teams.
    """
    df = load_matches()

    mask = (
        ((df["team1"] == team1) & (df["team2"] == team2)) |
        ((df["team1"] == team2) & (df["team2"] == team1))
    )
    h2h = df[mask].copy()

    total = len(h2h)
    team1_wins = int((h2h["winner"] == team1).sum())
    team2_wins = int((h2h["winner"] == team2).sum())

    matches = h2h[["match_id", "date", "venue", "winner", "toss_winner", "toss_decision"]].copy()
    matches["date"] = matches["date"].astype(str)

    return {
        "team1": team1,
        "team2": team2,
        "total_matches": total,
        f"{team1}_wins": team1_wins,
        f"{team2}_wins": team2_wins,
        "matches": matches.to_dict(orient="records")
    }


def get_team_stats_by_year() -> dict:
    """
    Returns wins and losses per team for each year.
    Output: list of { team, year, wins, losses, matches_played }
    """
    df = load_matches()
    teams = list(set(df["team1"].unique().tolist() + df["team2"].unique().tolist()))
    years = sorted(df["year"].unique().tolist())

    records = []
    for team in teams:
        for year in years:
            year_df = df[df["year"] == year]
            played = year_df[(year_df["team1"] == team) | (year_df["team2"] == team)]
            wins = int((played["winner"] == team).sum())
            losses = len(played) - wins
            if len(played) > 0:
                records.append({
                    "team": team,
                    "year": int(year),
                    "wins": wins,
                    "losses": losses,
                    "matches_played": len(played)
                })

    return records


def get_venue_stats() -> list:
    """Returns match counts per venue."""
    df = load_matches()
    venue_stats = (
        df.groupby("venue")
        .agg(
            total_matches=("match_id", "count"),
            home_wins=("winner", lambda x: (
                x.eq(df.loc[x.index, "team1"]).sum()
            ))
        )
        .reset_index()
        .sort_values("total_matches", ascending=False)
    )
    return venue_stats.to_dict(orient="records")


def get_latest_matches(n: int = 5) -> list:
    """Returns the n most recent matches."""
    df = load_matches().sort_values("date", ascending=False).head(n)
    df["date"] = df["date"].astype(str)
    return df.to_dict(orient="records")


def search_team_history(team: str) -> list:
    """Returns all matches involving a specific team."""
    df = load_matches()
    mask = (df["team1"] == team) | (df["team2"] == team)
    result = df[mask].copy().sort_values("date", ascending=False)
    result["date"] = result["date"].astype(str)
    return result.to_dict(orient="records")


if __name__ == "__main__":
    print("=== Year-wise wins ===")
    yw = get_year_wise_wins()
    for team, data in yw.items():
        print(f"  {team}: {data}")

    print("\n=== India vs Australia head-to-head ===")
    h2h = get_team_comparison("India", "Australia")
    print(f"  Total: {h2h['total_matches']}, India: {h2h['India_wins']}, Australia: {h2h['Australia_wins']}")

    print("\n=== Top 3 batsmen ===")
    summary = get_player_summary()
    for p in summary["top_batsmen"][:3]:
        print(f"  {p['name']} ({p['team']}): {p['runs']} runs")
