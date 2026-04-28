"""
voice/voice_assistant.py — Voice Assistant for Cricket AI System

Pipeline: microphone → speech recognition → chatbot → text-to-speech

Requirements:
    pip install SpeechRecognition pyttsx3

On Windows, also install PyAudio:
    pip install pyaudio

Usage:
    python voice_assistant.py
    python voice_assistant.py --text-mode    (text input fallback)
"""

import sys
import os
import argparse
import threading

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.chatbot import Chatbot

# ─── TTS Setup ────────────────────────────────────────────────────────────────
try:
    import pyttsx3
    tts_engine = pyttsx3.init()
    tts_engine.setProperty("rate", 165)    # words per minute
    tts_engine.setProperty("volume", 0.9)
    TTS_AVAILABLE = True
except Exception:
    TTS_AVAILABLE = False
    print("⚠️  pyttsx3 not available — text output only.")

# ─── Speech Recognition Setup ────────────────────────────────────────────────
try:
    import speech_recognition as sr
    recognizer = sr.Recognizer()
    recognizer.energy_threshold = 4000
    recognizer.dynamic_energy_threshold = True
    MIC_AVAILABLE = True
except Exception:
    MIC_AVAILABLE = False
    print("⚠️  SpeechRecognition not available — using text mode.")


# ─── Helper Functions ─────────────────────────────────────────────────────────

def speak(text: str):
    """Convert text to speech. Falls back to print if TTS unavailable."""
    clean_text = text.replace("**", "").replace("•", "-").replace("🏏", "").replace("🏆", "").replace("✅", "").replace("❌", "")
    print(f"🤖 Assistant: {text}")
    if TTS_AVAILABLE:
        try:
            tts_engine.say(clean_text)
            tts_engine.runAndWait()
        except Exception as e:
            print(f"TTS error: {e}")


def listen(timeout: int = 5, phrase_limit: int = 10) -> str:
    """
    Listen to microphone input and return transcribed text.
    Returns empty string if nothing captured.
    """
    if not MIC_AVAILABLE:
        return ""

    try:
        with sr.Microphone() as source:
            print("🎙️  Listening... (speak now)")
            recognizer.adjust_for_ambient_noise(source, duration=0.5)
            audio = recognizer.listen(source, timeout=timeout, phrase_time_limit=phrase_limit)

        # Try Google Speech Recognition first (requires internet)
        try:
            text = recognizer.recognize_google(audio, language="en-IN")
            print(f"👂 You said: '{text}'")
            return text
        except sr.UnknownValueError:
            speak("Sorry, I didn't catch that. Please try again.")
            return ""
        except sr.RequestError:
            # Offline fallback using Sphinx (optional)
            try:
                text = recognizer.recognize_sphinx(audio)
                print(f"👂 You said (sphinx): '{text}'")
                return text
            except Exception:
                speak("Network unavailable. Please check your internet connection.")
                return ""

    except sr.WaitTimeoutError:
        print("⏱️  No speech detected.")
        return ""
    except OSError:
        print("⚠️  No microphone found. Switching to text mode.")
        return ""


def get_text_input() -> str:
    """Fallback: get input from keyboard."""
    try:
        return input("⌨️  You: ").strip()
    except (EOFError, KeyboardInterrupt):
        return "exit"


# ─── Main Voice Assistant Loop ────────────────────────────────────────────────

class VoiceAssistant:
    """
    Main voice assistant that integrates speech I/O with the cricket chatbot.
    """

    WAKE_WORDS = ["cricket", "hey cricket", "hello cricket", "assistant"]
    EXIT_COMMANDS = ["exit", "quit", "bye", "goodbye", "stop"]

    def __init__(self, text_mode: bool = False):
        self.chatbot = Chatbot()
        self.text_mode = text_mode or not MIC_AVAILABLE
        self.running = False

    def start(self):
        """Start the voice assistant main loop."""
        self.running = True
        speak("Hello! I'm your Cricket AI voice assistant. Ask me anything about cricket!")
        print("\n" + "="*55)
        print("  🏏  Cricket AI Voice Assistant")
        print("  Say 'exit' or press Ctrl+C to stop.")
        print("  Mode:", "Text Input" if self.text_mode else "Voice Input")
        print("="*55 + "\n")

        if not self.text_mode:
            speak("I'm listening. You can ask me things like: Tell me the latest match, India stats, or Top players.")

        while self.running:
            try:
                # Get input
                if self.text_mode:
                    user_input = get_text_input()
                else:
                    user_input = listen()
                    if not user_input:
                        continue

                # Exit check
                if user_input.lower() in self.EXIT_COMMANDS:
                    speak("Goodbye! Hope you enjoyed the cricket stats!")
                    self.running = False
                    break

                # Skip empty
                if not user_input.strip():
                    continue

                # Get chatbot response
                response = self.chatbot.respond(user_input)
                speak(response)

            except KeyboardInterrupt:
                speak("Goodbye!")
                self.running = False
                break

    def ask(self, query: str) -> str:
        """Ask a single question and return the spoken response (for API use)."""
        response = self.chatbot.respond(query)
        speak(response)
        return response


# ─── Entry Point ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Cricket AI Voice Assistant")
    parser.add_argument(
        "--text-mode",
        action="store_true",
        help="Use keyboard input instead of microphone"
    )
    parser.add_argument(
        "--ask",
        type=str,
        default=None,
        help="Ask a single question and exit (e.g., --ask 'Who won in 2023?')"
    )
    args = parser.parse_args()

    assistant = VoiceAssistant(text_mode=args.text_mode)

    if args.ask:
        # Single query mode
        response = assistant.ask(args.ask)
        print(f"Response: {response}")
    else:
        # Interactive loop
        assistant.start()


if __name__ == "__main__":
    main()
