# SpamSense — Message Classifier

A spam message classifier web app built with Python (Flask + Naive Bayes ML) and vanilla JavaScript. Paste any message and instantly see whether it's spam or ham with confidence scores and probability bars. Built as a beginner full-stack project combining machine learning and web development.

---

## Features

- Classifies any message as spam or ham instantly
- Shows confidence score and probability bars
- Highlights key words that triggered the decision
- Recent checks history
- Clean dark-themed UI

---

## Tech Stack

- Backend — Python, Flask
- ML Model — Scikit-learn (Naive Bayes + TF-IDF)
- Frontend — HTML, CSS, Vanilla JS
- Deployment — PythonAnywhere

---

## How It Works

1. Message is preprocessed — lowercased, URLs and numbers normalized, punctuation removed
2. Converted to numerical features using TF-IDF vectorization with bigrams
3. Naive Bayes classifier predicts spam or ham
4. Confidence scores returned to the frontend via Flask API

---

## Project Structure

```
spamsense/
├── app.py
├── templates/
│   └── index.html
├── requirements.txt
└── README.md
```

---

## Run Locally

Clone the repo

```
git clone https://github.com/khateebarifparvez-oss/SpamSense.git
cd spamsense

Install dependencies:

pip install flask scikit-learn
Run the app
python app.py
Open in browser
http://127.0.0.1:5000

## API
Classify a message
```
POST /classify
Body: { "message": "your text here" }
Response: { "prediction": "spam", "spam_probability": 97.4, "ham_probability": 2.6, "confidence": 97.4 }
```

Get model stats

```
GET /stats
Response: { "training_samples": 70, "test_accuracy": 85.7, "spam_count": 35, "ham_count": 35 }
```
## To Improve Accuracy
- Replace built-in training data with the SMS Spam Collection Dataset from Kaggle (5,574 real messages)
- Add NLTK stemming and stopword removal
- Try Logistic Regression instead of Naive Bayes

