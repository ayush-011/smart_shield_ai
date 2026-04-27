"""
SmartShield AI — Model Training Script
=======================================
This script does the following:
1. Downloads the SMS Spam Collection dataset
2. Cleans and preprocesses the text
3. Converts text to numbers using TF-IDF
4. Trains a Naive Bayes classifier
5. Evaluates the model (accuracy, precision, recall)
6. Saves the model and vectorizer using pickle

Run this ONCE before starting the Flask server.
Usage: python model/train_model.py
"""

import os
import re
import pickle
import urllib.request
import zipfile
import io

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix


# ──────────────────────────────────────────────
# STEP 1: Download & Load the Dataset
# ──────────────────────────────────────────────

def download_dataset():
    """
    Downloads the SMS Spam Collection dataset from UCI Machine Learning Repository.
    This dataset has 5,574 SMS messages labeled as 'ham' (legitimate) or 'spam'.
    """
    dataset_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"
    dataset_path = os.path.join(os.path.dirname(__file__), "SMSSpamCollection")

    if os.path.exists(dataset_path):
        print("✅ Dataset already exists. Skipping download.")
        return dataset_path

    print("📥 Downloading SMS Spam Collection dataset...")
    try:
        response = urllib.request.urlopen(dataset_url)
        zip_data = io.BytesIO(response.read())

        with zipfile.ZipFile(zip_data, 'r') as zip_ref:
            zip_ref.extractall(os.path.dirname(__file__))

        print("✅ Dataset downloaded successfully!")
        return dataset_path
    except Exception as e:
        print(f"❌ Download failed: {e}")
        print("📝 Creating a built-in dataset instead...")
        return create_builtin_dataset()


def create_builtin_dataset():
    """
    Creates a built-in dataset if the download fails.
    Contains a good mix of spam, scam, phishing, and legitimate messages.
    """
    dataset_path = os.path.join(os.path.dirname(__file__), "SMSSpamCollection")

    messages = [
        # ── SPAM MESSAGES ──
        ("spam", "WINNER!! As a valued network customer you have been selected to receive a £900 prize reward! To claim call 09061701461. Claim code KL341. Valid 12 hours only."),
        ("spam", "Free entry in 2 a weekly comp to win FA Cup final tkts 21st May 2005. Text FA to 87121 to receive entry question(std txt rate) T&C's apply 08452810075over18's"),
        ("spam", "URGENT! You have won a 1 week free membership in our £100,000 Prize Jackpot! Txt the word: CLAIM to No: 81010 T&C www.dbuk.net LCCLTD POBOX 4403LDNW1A7RW18"),
        ("spam", "Congratulations! You've been selected for a free iPhone 15! Click here to claim your prize now: bit.ly/free-iphone"),
        ("spam", "You have been chosen to receive a $1000 Walmart gift card! Go to http://bit.ly/walmart-gift to claim now."),
        ("spam", "CASH PRIZE! Claim your $5000 award. Call now 1-800-555-0199. Limited time offer expires today!"),
        ("spam", "Hey! You've won a luxury cruise trip! Reply WIN to 44255 to book your spot. Act fast, only 3 spots left!"),
        ("spam", "Double your investment in 30 days! Guaranteed returns! Contact us at invest@quickmoney.com"),
        ("spam", "Last chance! 90% off designer watches. Limited stock. Order now at www.cheapwatches.biz"),
        ("spam", "ALERT: Your account has been compromised. Click http://secure-bank.phishing.com to verify immediately"),
        ("spam", "Free ringtone! Text MUSIC to 87121 and get unlimited downloads! Only $5.99/week. Cancel anytime."),
        ("spam", "You are a WINNER! Call 08000839402 to collect your prize worth £2000!"),
        ("spam", "IMPORTANT: Your parcel could not be delivered. Confirm your address at http://track-parcel.scam.com"),
        ("spam", "Make $500/day working from home! No experience needed! Visit www.easy-money-scam.com"),
        ("spam", "Your Netflix account has been suspended. Update payment at http://netflix-update.phishing.com"),
        ("spam", "Get pills at 80% discount! No prescription needed! Visit www.cheap-pharmacy.spam.com"),
        ("spam", "You have 2 unread messages from your bank. Login at http://bank-secure.phishing.net to view"),
        ("spam", "Act now! Your tax refund of $3,247 is waiting. Click to claim: http://irs-refund.scam.com"),
        ("spam", "Hot singles in your area want to meet you! Join free at www.dating-scam.com"),
        ("spam", "Your Apple ID was used to sign in. If this wasn't you, click: http://apple-verify.phishing.com"),
        ("spam", "FREE ENTRY: Win a brand new car! Text CAR to 97277. T&Cs at www.free-car.spam.co.uk"),
        ("spam", "Earn $10,000 per month with our crypto trading bot! 100% automated. Join now!"),
        ("spam", "FINAL WARNING: Your computer has been infected. Call Microsoft Support at 1-888-555-FAKE"),
        ("spam", "Congratulations, you've been pre-approved for a $50,000 loan! Bad credit OK! Apply now."),
        ("spam", "Your Amazon order #12345 has been cancelled. Verify your account: http://amazon.phishing.com"),
        ("spam", "Limited offer: Buy 1 get 3 free! Premium supplements at unbelievable prices! Order now!"),
        ("spam", "URGENT: Your social security number has been compromised. Call 1-800-FAKE-SSN immediately"),
        ("spam", "You've been selected for a government grant of $9,500! No repayment needed. Apply today!"),
        ("spam", "Binary options trading - make 95% profit in 60 seconds! Start with just $250!"),
        ("spam", "Dear customer, your Google account will be deleted in 24 hours. Verify: http://google.phishing.com"),

        # ── LEGITIMATE (HAM) MESSAGES ──
        ("ham", "Hey, are you coming to the party tonight?"),
        ("ham", "I'll be there in 10 minutes, stuck in traffic."),
        ("ham", "Can you pick up some milk on your way home?"),
        ("ham", "The meeting has been rescheduled to 3pm tomorrow."),
        ("ham", "Happy birthday! Hope you have an amazing day!"),
        ("ham", "Thanks for sending me the report. I'll review it by Friday."),
        ("ham", "Mom said dinner is at 7. Don't be late!"),
        ("ham", "Did you finish the homework for tomorrow's class?"),
        ("ham", "I'll call you later, in a meeting right now."),
        ("ham", "Just saw your email. Let me check and get back to you."),
        ("ham", "Running late, save me a seat please!"),
        ("ham", "Great presentation today! Really well done."),
        ("ham", "Can we meet at the library at 4pm to study?"),
        ("ham", "I booked the restaurant for Saturday night. 8pm."),
        ("ham", "Don't forget to bring your laptop tomorrow."),
        ("ham", "The kids are at soccer practice until 5."),
        ("ham", "Just landed safely. Will text when I get to the hotel."),
        ("ham", "Please remember to take your medicine before bed."),
        ("ham", "Good luck on your exam tomorrow! You'll do great."),
        ("ham", "I left my keys on the kitchen counter."),
        ("ham", "Want to grab coffee after work today?"),
        ("ham", "The project deadline has been extended to next Monday."),
        ("ham", "Sorry I missed your call. What's up?"),
        ("ham", "I'm at the grocery store. Need anything?"),
        ("ham", "Let's plan the trip this weekend. Are you free Sunday?"),
        ("ham", "Thanks for the birthday wishes! Means a lot."),
        ("ham", "Can you send me the notes from today's lecture?"),
        ("ham", "Your dentist appointment is confirmed for Tuesday at 10am."),
        ("ham", "I made dinner reservations for our anniversary."),
        ("ham", "The package was delivered to the front door."),
        ("ham", "I'll pick you up from the airport at 6pm."),
        ("ham", "Hope you're feeling better. Take care of yourself!"),
        ("ham", "The wifi password is sunshine2024."),
        ("ham", "Can you water the plants while I'm away?"),
        ("ham", "Just finished my run - 5 miles today!"),
        ("ham", "Let me know when you're ready to leave."),
        ("ham", "I forwarded you the invitation to the conference."),
        ("ham", "Dad says the car needs an oil change."),
        ("ham", "Are we still on for movie night Friday?"),
        ("ham", "The weather looks great for the picnic tomorrow."),
    ]

    with open(dataset_path, 'w', encoding='utf-8') as f:
        for label, text in messages:
            f.write(f"{label}\t{text}\n")

    print("✅ Built-in dataset created successfully!")
    return dataset_path


def load_dataset(dataset_path):
    """
    Loads the dataset into a pandas DataFrame.
    The file is tab-separated with columns: label, message
    """
    print("📂 Loading dataset...")
    df = pd.read_csv(
        dataset_path,
        sep='\t',
        header=None,
        names=['label', 'message'],
        encoding='latin-1'
    )

    print(f"   Total messages: {len(df)}")
    print(f"   Spam messages:  {df[df['label'] == 'spam'].shape[0]}")
    print(f"   Ham messages:   {df[df['label'] == 'ham'].shape[0]}")
    return df


# ──────────────────────────────────────────────
# STEP 2: Text Preprocessing (Cleaning)
# ──────────────────────────────────────────────

def preprocess_text(text):
    """
    Cleans a single text message:
    1. Convert to lowercase          → "FREE" becomes "free"
    2. Remove URLs                   → removes http://... links
    3. Remove email addresses        → removes user@domain.com
    4. Remove phone numbers          → removes long digit sequences
    5. Remove special characters     → keeps only letters and spaces
    6. Remove extra whitespace       → "hello   world" → "hello world"

    WHY? The model should focus on word meaning, not formatting.
    """
    # Convert to lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r'http\S+|www\.\S+', ' url ', text)

    # Remove email addresses
    text = re.sub(r'\S+@\S+', ' email ', text)

    # Remove phone numbers (sequences of 7+ digits)
    text = re.sub(r'\b\d{7,}\b', ' phone ', text)

    # Remove special characters and numbers, keep only letters
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)

    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    return text


# ──────────────────────────────────────────────
# STEP 3: Train the Model
# ──────────────────────────────────────────────

def train_model():
    """Main training function that orchestrates all steps."""

    print("=" * 55)
    print("🛡️  SmartShield AI — Model Training")
    print("=" * 55)

    # Step 1: Get the dataset
    dataset_path = download_dataset()
    df = load_dataset(dataset_path)

    # Step 2: Preprocess all messages
    print("\n🔧 Preprocessing text...")
    df['clean_message'] = df['message'].apply(preprocess_text)

    # Show examples of cleaning
    print("\n   Examples of preprocessing:")
    for i in range(min(3, len(df))):
        print(f"   Original:  {df['message'].iloc[i][:60]}...")
        print(f"   Cleaned:   {df['clean_message'].iloc[i][:60]}...")
        print()

    # Step 3: Convert labels to numbers (ham=0, spam=1)
    df['label_num'] = df['label'].map({'ham': 0, 'spam': 1})

    # Step 4: Split into training (80%) and testing (20%) sets
    # WHY? We train on 80% and test on 20% to check if the model
    # can handle messages it has never seen before.
    X_train, X_test, y_train, y_test = train_test_split(
        df['clean_message'],
        df['label_num'],
        test_size=0.2,
        random_state=42,       # For reproducible results
        stratify=df['label_num']  # Keep spam/ham ratio balanced
    )

    print(f"📊 Data split:")
    print(f"   Training set: {len(X_train)} messages")
    print(f"   Testing set:  {len(X_test)} messages")

    # Step 5: TF-IDF Vectorization
    # ─────────────────────────────
    # TF-IDF = Term Frequency × Inverse Document Frequency
    #
    # Term Frequency (TF):
    #   How often a word appears in ONE message.
    #   "free free free" → "free" has high TF
    #
    # Inverse Document Frequency (IDF):
    #   How rare a word is across ALL messages.
    #   "the" appears everywhere → low IDF (not useful)
    #   "winner" appears mostly in spam → high IDF (very useful!)
    #
    # TF-IDF = TF × IDF → gives high scores to words that are
    # frequent in a message but rare overall = distinctive words!
    # ─────────────────────────────

    print("\n🔢 Converting text to TF-IDF features...")
    tfidf_vectorizer = TfidfVectorizer(
        max_features=5000,     # Use top 5000 most important words
        stop_words='english',  # Remove common words like "the", "is", "and"
        ngram_range=(1, 2),    # Use single words AND word pairs
        min_df=2               # Word must appear in at least 2 messages
    )

    X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)
    X_test_tfidf = tfidf_vectorizer.transform(X_test)

    print(f"   Vocabulary size: {len(tfidf_vectorizer.vocabulary_)} words")
    print(f"   Feature matrix shape: {X_train_tfidf.shape}")

    # Step 6: Train Naive Bayes Classifier
    # ─────────────────────────────────────
    # Naive Bayes uses Bayes' Theorem:
    #   P(spam | words) = P(words | spam) × P(spam) / P(words)
    #
    # "Naive" because it assumes words are independent of each other.
    # This assumption is technically wrong, but it works surprisingly
    # well in practice for text classification!
    #
    # MultinomialNB is specifically designed for text/count data.
    # ─────────────────────────────────────

    print("\n🧠 Training Naive Bayes classifier...")
    model = MultinomialNB(alpha=0.1)  # alpha = smoothing parameter
    model.fit(X_train_tfidf, y_train)
    print("   ✅ Model trained successfully!")

    # Step 7: Evaluate the Model
    print("\n📈 Evaluating model performance...")
    y_pred = model.predict(X_test_tfidf)

    accuracy = accuracy_score(y_test, y_pred)
    print(f"\n   ✅ Accuracy: {accuracy:.2%}")

    print("\n   Classification Report:")
    print("   " + "-" * 45)
    report = classification_report(y_test, y_pred, target_names=['Ham', 'Spam'])
    for line in report.split('\n'):
        print(f"   {line}")

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    print(f"\n   Confusion Matrix:")
    print(f"   Predicted →     Ham    Spam")
    print(f"   Actual Ham:   {cm[0][0]:5d}   {cm[0][1]:5d}")
    print(f"   Actual Spam:  {cm[1][0]:5d}   {cm[1][1]:5d}")

    # Step 8: Save Model & Vectorizer
    model_dir = os.path.dirname(__file__)

    model_path = os.path.join(model_dir, 'spam_model.pkl')
    vectorizer_path = os.path.join(model_dir, 'tfidf_vectorizer.pkl')

    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"\n💾 Model saved to: {model_path}")

    with open(vectorizer_path, 'wb') as f:
        pickle.dump(tfidf_vectorizer, f)
    print(f"💾 Vectorizer saved to: {vectorizer_path}")

    # Show top spam-indicating words
    print("\n🔍 Top 15 Spam-Indicating Words:")
    feature_names = tfidf_vectorizer.get_feature_names_out()
    spam_log_prob = model.feature_log_prob_[1]  # Class 1 = spam
    ham_log_prob = model.feature_log_prob_[0]   # Class 0 = ham
    spam_importance = spam_log_prob - ham_log_prob
    top_spam_indices = np.argsort(spam_importance)[-15:][::-1]
    for idx in top_spam_indices:
        print(f"   • {feature_names[idx]}")

    print("\n" + "=" * 55)
    print("🎉 Training complete! Model is ready for predictions.")
    print("=" * 55)

    return model, tfidf_vectorizer


# ──────────────────────────────────────────────
# Run the training
# ──────────────────────────────────────────────

if __name__ == '__main__':
    train_model()
