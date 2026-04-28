"""Quick functional test for Cricket AI System"""
import sys
sys.path.insert(0, '.')

print("=== Testing Data Loader ===")
from data.loader import (
    load_matches, load_players, get_year_wise_wins,
    get_player_summary, get_team_comparison, get_latest_matches
)

m = load_matches()
p = load_players()
print(f"Matches loaded: {len(m)}")
print(f"Players loaded: {len(p)}")

yw = get_year_wise_wins()
print(f"Teams tracked: {list(yw.keys())}")

h2h = get_team_comparison("India", "Australia")
print(f"India vs Australia: {h2h['total_matches']} matches, "
      f"India wins: {h2h.get('India_wins', 0)}, "
      f"Australia wins: {h2h.get('Australia_wins', 0)}")

summ = get_player_summary()
top = summ["top_batsmen"][0]
print(f"Top scorer: {top['name']} ({top['team']}) - {top['runs']} runs")

latest = get_latest_matches(1)[0]
print(f"Latest match: {latest['team1']} vs {latest['team2']} → Winner: {latest['winner']}")
print("DATA LOADER: OK\n")

print("=== Testing Chatbot ===")
from models.chatbot import Chatbot
bot = Chatbot()

queries = [
    "Who won most matches in 2023?",
    "India stats",
    "Top run scorer",
    "India vs Australia head to head",
    "Virat Kohli stats",
    "Latest match",
]
for q in queries:
    resp = bot.respond(q)
    print(f"Q: {q}")
    print(f"A: {resp[:100]}...")
    print()
print("CHATBOT: OK\n")

print("=== Testing ML Predictor ===")
from models.predictor import MatchPredictor
pred = MatchPredictor()
acc = pred.train(force_retrain=True)
if acc > 0:
    print(f"Model accuracy: {acc*100:.1f}%")
result = pred.predict("India", "Australia", "Wankhede Stadium Mumbai", "India", "bat")
print(f"India vs Australia → Predicted: {result['predicted_winner']} (Confidence: {result['confidence']}%)")
print(f"Feature importance: {pred.feature_importance()}")
print("PREDICTOR: OK\n")

print("=== ALL TESTS PASSED ===")
