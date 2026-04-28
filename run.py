"""
run.py — Unified launcher for Cricket AI System

Usage:
    python run.py                  # Start dashboard (Streamlit)
    python run.py --backend        # Start Flask API only
    python run.py --all            # Start both (uses threading)
    python run.py --train          # Train ML model
    python run.py --chat           # CLI chatbot mode
    python run.py --voice          # Voice assistant
    python run.py --voice --text   # Voice assistant in text mode
"""


import sys
import os
import argparse
import subprocess
import threading

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)


def start_backend():
    """Start Flask backend API."""
    print("🚀 Starting Flask backend on http://127.0.0.1:5000 ...")
    subprocess.run([sys.executable, os.path.join(BASE_DIR, "backend", "app.py")])


def start_frontend():
    """Start Streamlit dashboard."""
    print("🌐 Starting Streamlit dashboard on http://localhost:8501 ...")
    subprocess.run([
        sys.executable, "-m", "streamlit", "run",
        os.path.join(BASE_DIR, "frontend", "app.py")
    ])


def train_model():
    """Train the ML prediction model."""
    print("🤖 Training ML model...")
    from models.predictor import MatchPredictor
    p = MatchPredictor()
    acc = p.train(force_retrain=True)
    if acc > 0:
        print(f"✅ Training complete. Accuracy: {acc * 100:.1f}%")
    else:
        print("✅ Model loaded from disk.")


def cli_chat():
    """Interactive CLI chatbot."""
    from models.chatbot import Chatbot
    bot = Chatbot()
    print("\n" + "="*50)
    print("  🏏  Cricket AI Chatbot (CLI Mode)")
    print("  Type 'exit' to quit.")
    print("="*50 + "\n")
    while True:
        try:
            q = input("You: ").strip()
            if q.lower() in ["exit", "quit", "bye"]:
                print("Goodbye! 🏏")
                break
            if q:
                print(f"Bot: {bot.respond(q)}\n")
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break


def main():
    parser = argparse.ArgumentParser(description="Cricket AI System Launcher")
    parser.add_argument("--backend", action="store_true", help="Start Flask API")
    parser.add_argument("--all", action="store_true", help="Start both backend and frontend")
    parser.add_argument("--train", action="store_true", help="Train ML model")
    parser.add_argument("--chat", action="store_true", help="CLI chatbot")
    parser.add_argument("--voice", action="store_true", help="Voice assistant")
    parser.add_argument("--text", action="store_true", help="Use text mode for voice assistant")
    args = parser.parse_args()

    if args.train:
        train_model()
    elif args.chat:
        cli_chat()
    elif args.voice:
        cmd = [sys.executable, os.path.join(BASE_DIR, "voice", "voice_assistant.py")]
        if args.text:
            cmd.append("--text-mode")
        subprocess.run(cmd)
    elif args.backend:
        start_backend()
    elif args.all:
        # Run backend in thread, frontend in main
        t = threading.Thread(target=start_backend, daemon=True)
        t.start()
        import time
        time.sleep(2)
        start_frontend()
    else:
        # Default: start Streamlit dashboard
        start_frontend()


if __name__ == "__main__":
    main()
