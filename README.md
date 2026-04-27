# 🛡️ SmartShield AI — Spam, Scam & Phishing Detection System

An AI-powered web application that detects spam, scam, and phishing messages using Machine Learning.

## Tech Stack
- **Backend:** Python, Flask
- **ML Model:** Scikit-learn (TF-IDF + Multinomial Naive Bayes)
- **Frontend:** HTML, CSS, JavaScript
- **Model Persistence:** Pickle

## Features
- Real-time spam/ham classification
- Confidence score with animated gauge
- Risk level indicator (Safe → Critical)
- Key word highlighting (explainable AI)
- Text preprocessing visualization
- Quick-test example messages
- Premium dark glassmorphic UI

## Setup & Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train the model (run once)
python model/train_model.py

# 3. Start the server
python app.py

# 4. Open in browser
# http://127.0.0.1:5000
```

## API Endpoint

**POST** `/predict`

Request:
```json
{"message": "You've won a free iPhone! Click here to claim!"}
```

Response:
```json
{
  "prediction": "spam",
  "confidence": 97.5,
  "label": "⚠️ SPAM / SCAM DETECTED",
  "risk_level": "critical",
  "important_words": [{"word": "free", "score": 0.85, "tfidf": 0.45}],
  "preprocessed_text": "you ve won free iphone click here to claim"
}
```

## How It Works
1. **Text Preprocessing** — Lowercasing, URL/email removal, special char removal
2. **TF-IDF Vectorization** — Converts text to numerical features
3. **Naive Bayes Classification** — Predicts spam vs. ham with probabilities
4. **Explanation** — Highlights key words that influenced the prediction

## Project Structure
```
Spam Filter/
├── model/
│   ├── train_model.py
│   ├── spam_model.pkl          (generated)
│   └── tfidf_vectorizer.pkl    (generated)
├── app.py
├── templates/index.html
├── static/
│   ├── css/style.css
│   └── js/app.js
├── requirements.txt
└── README.md
```
