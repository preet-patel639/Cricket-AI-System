"""
backend/api_helper.py — Optional live cricket API integration hook.

Set CRICKET_API_KEY environment variable to enable live data.
Uses cricapi.com format by default.
"""

import os
import requests
from dotenv import load_dotenv

load_dotenv()

CRICKET_API_KEY = os.getenv("CRICKET_API_KEY", "688d978d-6242-40d3-92ec-88b8d865ba4c")
BASE_URL = "https://api.cricapi.com/v1"


def is_api_configured() -> bool:
    """Check if the live API key is set."""
    return bool(CRICKET_API_KEY)


def get_live_matches() -> dict:
    """Fetch currently live matches from cricapi.com."""
    if not is_api_configured():
        return {"status": "no_api_key", "message": "Set CRICKET_API_KEY to enable live data.", "data": []}

    try:
        resp = requests.get(
            f"{BASE_URL}/currentMatches",
            params={"apikey": CRICKET_API_KEY, "offset": 0},
            timeout=10
        )
        resp.raise_for_status()
        data = resp.json()
        return {"status": "success", "data": data.get("data", [])}
    except requests.exceptions.RequestException as e:
        return {"status": "error", "message": str(e), "data": []}


def get_match_info(match_id: str) -> dict:
    """Fetch details for a specific match."""
    if not is_api_configured():
        return {"status": "no_api_key", "data": {}}

    try:
        resp = requests.get(
            f"{BASE_URL}/match_info",
            params={"apikey": CRICKET_API_KEY, "id": match_id},
            timeout=10
        )
        resp.raise_for_status()
        return {"status": "success", "data": resp.json().get("data", {})}
    except requests.exceptions.RequestException as e:
        return {"status": "error", "message": str(e), "data": {}}


def get_player_info(player_id: str) -> dict:
    """Fetch details for a specific player."""
    if not is_api_configured():
        return {"status": "no_api_key", "data": {}}

    try:
        resp = requests.get(
            f"{BASE_URL}/players_info",
            params={"apikey": CRICKET_API_KEY, "id": player_id},
            timeout=10
        )
        resp.raise_for_status()
        return {"status": "success", "data": resp.json().get("data", {})}
    except requests.exceptions.RequestException as e:
        return {"status": "error", "message": str(e), "data": {}}


def get_live_score_summary() -> str:
    """Returns a human-readable live score summary string."""
    result = get_live_matches()
    if result["status"] != "success" or not result["data"]:
        return "No live matches currently available."

    lines = []
    for match in result["data"][:3]:
        name = match.get("name", "Unknown Match")
        status = match.get("status", "Status unknown")
        lines.append(f"🏏 {name}: {status}")

    return "\n".join(lines) if lines else "No live matches."
