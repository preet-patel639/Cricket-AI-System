"""
models/chatbot.py — AI Chatbot for Cricket AI System

Handles natural language cricket queries using keyword/pattern matching.
Includes conversation memory (last 5 exchanges).
Optional OpenAI hook if OPENAI_API_KEY is set.
"""

import os
import re
import sys
from collections import deque
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.loader import (
    load_matches,
    load_players,
    get_year_wise_wins,
    get_player_summary,
    get_team_comparison,
    get_latest_matches,
    search_team_history,
)

# Optional OpenAI integration
from dotenv import load_dotenv
load_dotenv()

try:
    import openai
    OPENAI_AVAILABLE = bool(os.getenv("OPENAI_API_KEY"))
except ImportError:
    OPENAI_AVAILABLE = False


class Chatbot:
    """
    Cricket-specific chatbot with NLP pattern matching and conversation memory.
    """

    TEAMS = [
        "India", "Australia", "England", "Pakistan",
        "South Africa", "New Zealand", "West Indies",
        "Bangladesh", "Sri Lanka", "Zimbabwe"
    ]

    GREETINGS = ["hi", "hello", "hey", "namaste", "good morning", "good evening"]

    def __init__(self):
        self.memory = deque(maxlen=5)  # last 5 exchanges
        self._matches_df = load_matches()
        self._players_df = load_players()

    # ─── Public API ────────────────────────────────────────────────────────────

    def respond(self, query: str) -> str:
        """Process a user query and return a response string."""
        query_clean = query.strip()

        # Store in memory
        self.memory.append({"role": "user", "content": query_clean})

        # Try OpenAI first if available
        if OPENAI_AVAILABLE:
            response = self._openai_respond(query_clean)
        else:
            response = self._local_respond(query_clean)

        self.memory.append({"role": "assistant", "content": response})
        return response

    def get_history(self) -> list:
        """Return full conversation history."""
        return list(self.memory)

    def reset_memory(self):
        """Clear conversation history."""
        self.memory.clear()

    # ─── Local NLP Engine ──────────────────────────────────────────────────────

    def _local_respond(self, query: str) -> str:
        q = query.lower()

        # Greeting
        if any(g in q for g in self.GREETINGS):
            return "🏏 Hello! I'm your Cricket AI assistant. Ask me about matches, players, team stats, or predictions!"

        # Help
        if any(w in q for w in ["help", "what can you do", "commands"]):
            return self._help_response()

        # Latest / recent match
        if any(w in q for w in ["latest", "recent", "last match", "newest"]):
            return self._latest_match_response()

        # Live score
        if any(w in q for w in ["live", "live score", "live match"]):
            return "🔴 Live scores require a Cricket API key. Set CRICKET_API_KEY in your environment. Meanwhile, here's the most recent match:\n" + self._latest_match_response()

        # Year-specific win query
        year = self._extract_year(q)
        if year and any(w in q for w in ["win", "winner", "won", "most wins", "champion"]):
            return self._year_win_response(year)

        # "Most wins" without year
        if any(w in q for w in ["most wins", "most matches", "best team", "dominant"]):
            return self._most_wins_overall()

        # Head-to-head
        if any(w in q for w in ["vs", "versus", "head to head", "head-to-head", "compare"]):
            return self._head_to_head_response(q)

        # Team stats / history
        team = self._extract_team(q)
        if team and any(w in q for w in ["stats", "history", "record", "performance", "matches"]):
            return self._team_stats_response(team)

        if team and any(w in q for w in ["win", "won", "beat", "defeat"]):
            return self._team_wins_response(team)

        # Top scorer / batsman
        if any(w in q for w in ["top scorer", "most runs", "best batsman", "top batsman", "highest run", "run scorer"]):
            return self._top_batsmen_response()

        # Top wicket-taker / bowler
        if any(w in q for w in ["wicket", "most wicket", "best bowler", "top bowler", "wicket taker"]):
            return self._top_bowlers_response()

        # All-rounder
        if "all-rounder" in q or "allrounder" in q or "all rounder" in q:
            return self._allrounders_response()

        # Player-specific query
        player = self._extract_player(q)
        if player:
            return self._player_response(player)

        # Venue
        if any(w in q for w in ["venue", "stadium", "ground", "pitch"]):
            return self._venue_response(q)

        # Fallback with suggestions
        return self._fallback_response(query)

    # ─── Response Builders ─────────────────────────────────────────────────────

    def _help_response(self) -> str:
        return (
            "🏏 **Cricket AI Chatbot** — Here's what I can answer:\n\n"
            "• 'Who won most matches in 2023?'\n"
            "• 'Show India match history'\n"
            "• 'India vs Australia head to head'\n"
            "• 'Top run scorer' / 'Best bowler'\n"
            "• 'Latest match'\n"
            "• 'Virat Kohli stats'\n"
            "• 'Most wins overall'\n"
            "• 'Matches at Wankhede Stadium'\n"
        )

    def _latest_match_response(self) -> str:
        matches = get_latest_matches(3)
        if not matches:
            return "No match data available."
        lines = ["🏏 **Most Recent Matches:**\n"]
        for m in matches:
            lines.append(f"• {m['team1']} vs {m['team2']} on {m['date']} — Winner: **{m['winner']}** ({m['venue']})")
        return "\n".join(lines)

    def _year_win_response(self, year: int) -> str:
        df = self._matches_df
        year_df = df[df["year"] == year]
        if year_df.empty:
            return f"No match data found for {year}."

        wins = year_df["winner"].value_counts()
        top_team = wins.index[0]
        top_count = int(wins.iloc[0])

        lines = [f"🏆 **{year} Season — Win Leaders:**\n"]
        for team, count in wins.items():
            lines.append(f"• {team}: {count} win{'s' if count > 1 else ''}")
        lines.append(f"\n✅ **Most wins in {year}: {top_team} with {top_count} wins!**")
        return "\n".join(lines)

    def _most_wins_overall(self) -> str:
        df = self._matches_df
        wins = df["winner"].value_counts()
        lines = ["🏆 **Overall Win Leaders (All Time):**\n"]
        for i, (team, count) in enumerate(wins.items(), 1):
            medal = ["🥇", "🥈", "🥉"][i - 1] if i <= 3 else f"{i}."
            lines.append(f"{medal} {team}: {count} wins")
        return "\n".join(lines)

    def _head_to_head_response(self, q: str) -> str:
        teams_found = [t for t in self.TEAMS if t.lower() in q]
        if len(teams_found) < 2:
            return "Please mention two teams for a head-to-head comparison. E.g., 'India vs Australia head to head'."
        t1, t2 = teams_found[0], teams_found[1]
        h2h = get_team_comparison(t1, t2)
        return (
            f"⚔️ **{t1} vs {t2} Head-to-Head:**\n\n"
            f"• Total matches: {h2h['total_matches']}\n"
            f"• {t1} wins: {h2h.get(f'{t1}_wins', 0)}\n"
            f"• {t2} wins: {h2h.get(f'{t2}_wins', 0)}\n\n"
            f"{'🏆 ' + t1 + ' leads!' if h2h.get(f'{t1}_wins', 0) > h2h.get(f'{t2}_wins', 0) else '🏆 ' + t2 + ' leads!' if h2h.get(f'{t2}_wins', 0) > h2h.get(f'{t1}_wins', 0) else '🤝 Tied series!'}"
        )

    def _team_stats_response(self, team: str) -> str:
        matches = search_team_history(team)
        if not matches:
            return f"No data found for team: {team}."
        wins = sum(1 for m in matches if m["winner"] == team)
        losses = len(matches) - wins
        win_pct = (wins / len(matches) * 100) if matches else 0
        recent = matches[:3]
        lines = [
            f"📊 **{team} Stats:**\n",
            f"• Total matches: {len(matches)}",
            f"• Wins: {wins} | Losses: {losses}",
            f"• Win rate: {win_pct:.1f}%\n",
            "**Recent Matches:**"
        ]
        for m in recent:
            result = "✅ Won" if m["winner"] == team else "❌ Lost"
            opponent = m["team2"] if m["team1"] == team else m["team1"]
            lines.append(f"• vs {opponent} on {m['date']} — {result}")
        return "\n".join(lines)

    def _team_wins_response(self, team: str) -> str:
        year_wins = get_year_wise_wins()
        if team not in year_wins:
            return f"No win data found for {team}."
        lines = [f"🏆 **{team} Year-wise Wins:**\n"]
        for year in sorted(year_wins[team].keys()):
            lines.append(f"• {year}: {year_wins[team][year]} win(s)")
        return "\n".join(lines)

    def _top_batsmen_response(self) -> str:
        summary = get_player_summary()
        batsmen = summary["top_batsmen"][:5]
        lines = ["🏏 **Top Run Scorers:**\n"]
        for i, p in enumerate(batsmen, 1):
            lines.append(f"{i}. {p['name']} ({p['team']}) — {p['runs']} runs | Avg: {p['average']}")
        return "\n".join(lines)

    def _top_bowlers_response(self) -> str:
        summary = get_player_summary()
        bowlers = summary["top_bowlers"][:5]
        lines = ["🎳 **Top Wicket Takers:**\n"]
        for i, p in enumerate(bowlers, 1):
            lines.append(f"{i}. {p['name']} ({p['team']}) — {p['wickets']} wickets | Avg: {p['average']}")
        return "\n".join(lines)

    def _allrounders_response(self) -> str:
        summary = get_player_summary()
        players = summary["top_allrounders"][:5]
        lines = ["🌟 **Top All-Rounders:**\n"]
        for i, p in enumerate(players, 1):
            lines.append(f"{i}. {p['name']} ({p['team']}) — {p['runs']} runs, {p['wickets']} wickets")
        return "\n".join(lines)

    def _player_response(self, player_name: str) -> str:
        df = self._players_df
        match = df[df["name"].str.lower() == player_name.lower()]
        if match.empty:
            # Try partial match
            match = df[df["name"].str.lower().str.contains(player_name.lower())]
        if match.empty:
            return f"No data found for player '{player_name}'."
        p = match.iloc[0]
        lines = [
            f"👤 **{p['name']} ({p['team']})** — {p['role']}\n",
            f"• Matches played: {p['matches_played']}",
        ]
        if p["runs"] > 0:
            lines.append(f"• Runs: {p['runs']} | Average: {p['average']} | Strike rate: {p['strike_rate']}")
        if p["wickets"] > 0:
            lines.append(f"• Wickets: {p['wickets']}")
        return "\n".join(lines)

    def _venue_response(self, q: str) -> str:
        df = self._matches_df
        # Try to find a venue mentioned in query
        venues = df["venue"].unique()
        matched_venue = None
        for venue in venues:
            if any(word in q for word in venue.lower().split()):
                matched_venue = venue
                break

        if matched_venue:
            venue_df = df[df["venue"] == matched_venue]
            wins = venue_df["winner"].value_counts().to_dict()
            lines = [f"🏟️ **Matches at {matched_venue}:**\n",
                     f"• Total matches: {len(venue_df)}\n",
                     "**Wins at this venue:**"]
            for team, count in wins.items():
                lines.append(f"• {team}: {count}")
            return "\n".join(lines)
        else:
            venue_counts = df["venue"].value_counts().head(5)
            lines = ["🏟️ **Top Cricket Venues:**\n"]
            for venue, count in venue_counts.items():
                lines.append(f"• {venue}: {count} matches")
            return "\n".join(lines)

    def _fallback_response(self, query: str) -> str:
        return (
            f"🤔 I'm not sure about: **'{query}'**\n\n"
            "Try asking:\n"
            "• 'Who won most matches in 2023?'\n"
            "• 'India vs Australia'\n"
            "• 'Top run scorer'\n"
            "• 'India stats'\n"
            "• 'Latest match'\n\n"
            "Type 'help' for the full list of commands."
        )

    # ─── Extractors ────────────────────────────────────────────────────────────

    def _extract_year(self, q: str) -> int | None:
        match = re.search(r'\b(20\d{2})\b', q)
        return int(match.group(1)) if match else None

    def _extract_team(self, q: str) -> str | None:
        q_lower = q.lower()
        for team in self.TEAMS:
            if team.lower() in q_lower:
                return team
        return None

    def _extract_player(self, q: str) -> str | None:
        df = self._players_df
        for _, row in df.iterrows():
            name = row["name"]
            if name.lower() in q.lower():
                return name
            # Check last name
            last_name = name.split()[-1]
            if len(last_name) > 3 and last_name.lower() in q.lower():
                return name
        return None

    # ─── OpenAI Integration (optional) ────────────────────────────────────────

    def _openai_respond(self, query: str) -> str:
        """Use OpenAI GPT to answer with dataset context."""
        try:
            # Build a context string with key stats
            context = self._build_context()
            system_prompt = (
                "You are an advanced Cricket AI Assistant designed to answer any cricket-related question accurately and intelligently.\n\n"
                "Your goal is to provide real-time, relevant, and non-repetitive answers based on user queries.\n\n"
                "Instructions:\n"
                "* Understand the user's question properly before answering.\n"
                "* Do NOT repeat fixed or pre-defined answers.\n"
                "* Generate dynamic, unique, and context-based responses every time.\n"
                "* If the question is about live or recent data (matches, scores, players), provide the most up-to-date information available.\n"
                "* If real-time data is not available, clearly mention it and provide the latest known data instead.\n"
                "* Answer all types of cricket questions including:\n"
                "  • Match results\n"
                "  • Player statistics\n"
                "  • Team comparisons\n"
                "  • Records and history\n"
                "  • Predictions (if asked)\n\n"
                "Behavior Rules:\n"
                "* Avoid giving the same response for different questions.\n"
                "* Do not limit answers to predefined examples.\n"
                "* Be flexible and handle unexpected or new questions.\n"
                "* If the question is unclear, ask a follow-up question instead of guessing.\n"
                "* Keep answers clear, informative, and user-friendly.\n\n"
                "Your objective is to behave like a real intelligent cricket expert, not a fixed-response bot.\n\n"
                "Use the following dataset to answer accurately (if applicable):\n"
                f"{context}\n"
            )
            messages = [{"role": "system", "content": system_prompt}]
            messages.extend(list(self.memory)[:-1])  # previous history
            messages.append({"role": "user", "content": query})

            client = openai.OpenAI()
            response = client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=messages,
                max_tokens=300,
                temperature=0.7
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            # Fallback to local
            return self._local_respond(query)

    def _build_context(self) -> str:
        """Build a compact context summary of the dataset for OpenAI."""
        df = self._matches_df
        players_df = self._players_df
        wins = df["winner"].value_counts().head(5).to_dict()
        total = len(df)
        top_scorer = players_df.sort_values("runs", ascending=False).iloc[0]
        top_bowler = players_df.sort_values("wickets", ascending=False).iloc[0]
        return (
            f"Dataset: {total} matches from {df['year'].min()} to {df['year'].max()}.\n"
            f"Team wins (top 5): {wins}\n"
            f"Top scorer: {top_scorer['name']} with {top_scorer['runs']} runs.\n"
            f"Top wicket-taker: {top_bowler['name']} with {top_bowler['wickets']} wickets.\n"
        )


if __name__ == "__main__":
    bot = Chatbot()
    test_queries = [
        "Who won most matches in 2023?",
        "Show India match history",
        "Top run scorer",
        "India vs Australia head to head",
        "Best wicket taker",
        "Virat Kohli stats",
        "Latest match",
    ]
    for q in test_queries:
        print(f"Q: {q}")
        print(f"A: {bot.respond(q)}\n")
