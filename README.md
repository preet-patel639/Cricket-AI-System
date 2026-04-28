# 🏏 Cricket AI System

A complete, production-ready Cricket AI System featuring real-time data handling, REST API backend, AI chatbot, voice assistant, interactive dashboard, and match prediction.

---

## 📁 Project Structure

```
cricket-ai-system/
├── data/
│   ├── raw/
│   │   ├── matches.csv         # Match records
│   │   └── players.csv         # Player statistics
│   └── loader.py               # Data loading & processing utilities
├── backend/
│   ├── app.py                  # Flask REST API
│   └── api_helper.py           # Live API integration hook
├── models/
│   ├── chatbot.py              # AI Chatbot (NLP-based)
│   ├── predictor.py            # ML match winner predictor
│   └── visualizer.py           # Chart generation utilities
├── voice/
│   └── voice_assistant.py      # Voice input/output module
├── frontend/
│   └── app.py                  # Streamlit dashboard
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup Instructions

### 1. Prerequisites
- Python 3.9 or higher
- pip (Python package manager)

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Download NLTK Data (one-time)
```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"
```

### 4. (Optional) Set OpenAI API Key for enhanced chatbot
```bash
# Windows
set OPENAI_API_KEY=your_key_here

# Linux/Mac
export OPENAI_API_KEY=your_key_here
```

---

## 🚀 Running the System

### Start the Flask Backend API
```bash
cd backend
python app.py
```
API runs at: http://127.0.0.1:5000

**Available Endpoints:**
| Endpoint | Method | Description |
|---|---|---|
| `/matches` | GET | All match records |
| `/players` | GET | All player statistics |
| `/team-stats` | GET | Year-wise team wins |
| `/chat` | POST | Chatbot query |
| `/predict` | POST | Match winner prediction |
| `/live-score` | GET | Latest match (sample) |

### Start the Streamlit Dashboard
```bash
cd frontend
streamlit run app.py
```
Dashboard runs at: http://localhost:8501

### Run Voice Assistant (requires microphone)
```bash
cd voice
python voice_assistant.py
```

### Train & Test Prediction Model
```bash
cd models
python predictor.py
```

---

## 🤖 Chatbot Example Queries

- "Who won most matches in 2023?"
- "Show India match history"
- "Top run scorer"
- "India vs Australia head to head"
- "Best wicket taker"
- "Matches played at Wankhede"

---

## 🎙️ Voice Commands

- "Tell me the latest match"
- "India stats"
- "Top players"
- "Who is the best batsman?"

---

## 📊 Dashboard Features

1. **🏏 Matches** — Filterable match history table
2. **👤 Players** — Player statistics with filters
3. **📊 Analytics** — Interactive charts (wins/year, head-to-head, player performance)
4. **🤖 Chatbot** — Chat UI with conversation history
5. **🎙️ Voice** — Voice query button

---

## 🔧 Optional Live API Integration

To use a real cricket API (e.g., cricapi.com):
1. Get an API key from https://cricapi.com
2. Set it in `backend/api_helper.py`
3. Live scores will automatically be fetched

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Backend | Flask (Python) |
| Data Processing | Pandas, NumPy |
| Machine Learning | scikit-learn (RandomForest) |
| Chatbot | NLTK + Pattern Matching |
| Voice | SpeechRecognition + pyttsx3 |
| Frontend | Streamlit |
| Visualization | Plotly |
