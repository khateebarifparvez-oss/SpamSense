from flask import Flask, request, jsonify, render_template
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import re
import string

app = Flask(__name__)

# ── Built-in training dataset ─────────────────────────────────────────────────
TRAINING_DATA = [
    # SPAM
    ("Congratulations! You've won a $1,000 Walmart gift card. Click now to claim!", "spam"),
    ("FREE entry in 2 a wkly comp to win FA Cup final tkts 21st May 2005!", "spam"),
    ("URGENT: Your account has been compromised. Verify now or lose access!", "spam"),
    ("You have been selected! Call now to claim your FREE prize worth $500!", "spam"),
    ("Earn $5000 per week working from home. No experience needed. Apply now!", "spam"),
    ("Click here to get a FREE iPhone 15 Pro. Limited time offer!", "spam"),
    ("Win a luxury cruise for 2! Reply WIN to claim your prize now.", "spam"),
    ("IMPORTANT: Your PayPal account will be suspended. Verify immediately!", "spam"),
    ("Make money fast! $3000 in 3 days. Guaranteed. No risk. Join now!", "spam"),
    ("You are a winner! Claim your cash prize of $10,000 before midnight!", "spam"),
    ("XXX Hot singles in your area want to meet you tonight! Click here!", "spam"),
    ("FINAL NOTICE: You owe $890. Pay now to avoid legal action.", "spam"),
    ("Free Ringtones! Txt MUSIC to 87066. 3 tones/wk. £3.00/wk. Opt out txt STOP", "spam"),
    ("Your loan has been approved! Get £5000 now. No credit check required.", "spam"),
    ("Congratulations ur awarded 500 of CD vouchers or 125gift guaranteed & free entry 2 100 wkly draw", "spam"),
    ("SIX chances to win CASH! From 100 to 20,000 pounds txt> CSH11 and send to 87575", "spam"),
    ("WINNER!! As a valued network customer you have been selected to receivea £900 prize reward!", "spam"),
    ("Had your mobile 11 months or more? You are entitled to update to the latest colour mobiles", "spam"),
    ("Urgent! call 09061749602 from landline. Your COMPLIMENTARY 4* Ibiza Holiday or 10,000 cash await collection", "spam"),
    ("You've been pre-approved for a $50,000 business loan. No collateral needed!", "spam"),
    ("CASH PRIZE OF £5000! Reply with your full name and address to claim.", "spam"),
    ("Lose 30 pounds in 30 days! Our miracle pill is guaranteed to work!", "spam"),
    ("Buy cheap meds online. Viagra, Cialis, no prescription required.", "spam"),
    ("Your computer is infected! Download our FREE antivirus NOW!", "spam"),
    ("Claim your lottery winnings. You have won the international lottery!", "spam"),
    ("Hot stock tips! AAPL going to $500 tomorrow. Buy now before it's too late!", "spam"),
    ("Send $100 to unlock your $10,000 inheritance from Nigeria.", "spam"),
    ("Work from home and earn $200 per hour. No skills needed!", "spam"),
    ("FREE vacation to Bahamas. Just pay shipping and handling.", "spam"),
    ("Your delivery is on hold. Click to reschedule: bit.ly/scam123", "spam"),
    ("Congratulations! You've been chosen for our exclusive cash reward program.", "spam"),
    ("DOUBLE YOUR BITCOIN in 24 hours! Guaranteed returns. Act now!", "spam"),
    ("Amazing weight loss secret discovered by a mom. Doctors hate her!", "spam"),
    ("Reply to unsubscribe or to get more FREE prizes and gifts!", "spam"),
    ("Your credit score can be fixed overnight! Call our experts now.", "spam"),

    # HAM
    ("Hey, are you free for lunch tomorrow? Was thinking we could try that new place.", "ham"),
    ("The meeting has been rescheduled to 3pm. Please update your calendar.", "ham"),
    ("I'll be home late tonight. Don't wait up for dinner.", "ham"),
    ("Can you pick up milk on your way home? We're out.", "ham"),
    ("Thanks for sending the report. I'll review it and get back to you.", "ham"),
    ("Happy birthday! Hope you have a fantastic day.", "ham"),
    ("The project deadline is next Friday. Let's sync up before then.", "ham"),
    ("Just checking in — how's your mom doing after the surgery?", "ham"),
    ("I finished the assignment. Can you proofread it before I submit?", "ham"),
    ("Dinner tonight at 7? I made pasta.", "ham"),
    ("Are you coming to the team lunch tomorrow? It's at the Italian place.", "ham"),
    ("Got your message. Will call you back in 10 minutes.", "ham"),
    ("The electricity bill is due on the 15th. Don't forget to pay it.", "ham"),
    ("We're having a small get-together on Saturday. Would love for you to come!", "ham"),
    ("I've attached the files you requested. Let me know if you need anything else.", "ham"),
    ("Can we move our 1:1 to Thursday? Something came up on Wednesday.", "ham"),
    ("The kids have a school play next week. You should come watch!", "ham"),
    ("Just landed. Will be at the hotel in 30 mins. Let's catch up over coffee.", "ham"),
    ("Your prescription is ready for pickup at the pharmacy.", "ham"),
    ("Reminder: Parent-teacher conference is this Thursday at 5pm.", "ham"),
    ("Good news — the package you ordered has been shipped! Tracking: 1Z999AA1", "ham"),
    ("Hi, just a reminder that your dentist appointment is tomorrow at 10am.", "ham"),
    ("The code review comments are up. Take a look when you get a chance.", "ham"),
    ("We're watching a movie at mine tonight. Come over around 8!", "ham"),
    ("Please find attached the invoice for this month's services.", "ham"),
    ("I think I left my jacket at your place. Can I come grab it tomorrow?", "ham"),
    ("The quarterly report is ready. I've shared it to the team drive.", "ham"),
    ("Good morning! Just wanted to check if you saw my earlier email.", "ham"),
    ("Sure, I can help you move this weekend. What time do you need me?", "ham"),
    ("Your order #45231 has been delivered. Thank you for shopping with us.", "ham"),
    ("Hey can you send me the notes from today's lecture? I missed class.", "ham"),
    ("The wifi password at the office changed. New one is TechHub2024!", "ham"),
    ("I've booked the conference room for our meeting. See you at 2pm.", "ham"),
    ("Great work on the presentation today! The client was really impressed.", "ham"),
    ("Running 10 mins late. Start without me and I'll join as soon as I can.", "ham"),
]

# ── Text preprocessing ────────────────────────────────────────────────────────
def preprocess(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', ' url ', text)
    text = re.sub(r'\d+', ' num ', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# ── Train model ───────────────────────────────────────────────────────────────
texts = [preprocess(t) for t, _ in TRAINING_DATA]
labels = [l for _, l in TRAINING_DATA]

X_train, X_test, y_train, y_test = train_test_split(
    texts, labels, test_size=0.2, random_state=42, stratify=labels
)

model = Pipeline([
    ('tfidf', TfidfVectorizer(ngram_range=(1, 2), max_features=5000)),
    ('clf', MultinomialNB(alpha=0.1)),
])
model.fit(X_train, y_train)

acc = accuracy_score(y_test, model.predict(X_test))
print(f"Model trained. Test accuracy: {acc:.1%} on {len(X_test)} samples.")

# ── Routes ────────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/classify', methods=['POST'])
def classify():
    data = request.get_json()
    message = data.get('message', '').strip()
    if not message:
        return jsonify({'error': 'No message provided'}), 400

    processed = preprocess(message)
    prediction = model.predict([processed])[0]
    proba = model.predict_proba([processed])[0]
    classes = model.classes_.tolist()
    spam_prob = proba[classes.index('spam')]
    ham_prob = proba[classes.index('ham')]

    # Extract top features
    tfidf = model.named_steps['tfidf']
    clf = model.named_steps['clf']
    vec = tfidf.transform([processed])
    feature_names = tfidf.get_feature_names_out()
    scores = (vec.toarray()[0] * clf.feature_log_prob_[classes.index(prediction)])
    top_indices = scores.argsort()[-5:][::-1]
    top_words = [feature_names[i] for i in top_indices if vec.toarray()[0][i] > 0]

    return jsonify({
        'prediction': prediction,
        'spam_probability': round(float(spam_prob) * 100, 1),
        'ham_probability': round(float(ham_prob) * 100, 1),
        'confidence': round(float(max(spam_prob, ham_prob)) * 100, 1),
        'top_words': top_words[:4],
        'message_length': len(message),
    })

@app.route('/stats')
def stats():
    return jsonify({
        'training_samples': len(TRAINING_DATA),
        'spam_count': sum(1 for _, l in TRAINING_DATA if l == 'spam'),
        'ham_count': sum(1 for _, l in TRAINING_DATA if l == 'ham'),
        'test_accuracy': round(acc * 100, 1),
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)