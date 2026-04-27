"""
SmartShield AI — Flask Backend
==============================
This file creates a web server with two routes:
1. GET  /         → Serves the frontend HTML page
2. POST /predict  → Accepts text, returns spam/ham prediction

The /predict endpoint:
- Receives JSON: {"message": "some text here"}
- Preprocesses the text (same cleaning as training)
- Runs it through the saved TF-IDF vectorizer
- Gets prediction from the saved Naive Bayes model
- Returns JSON with prediction, confidence, and important words

Usage: python app.py
Then open http://127.0.0.1:5000 in your browser
"""

import os
import re
import pickle
import numpy as np
from urllib.parse import urlparse
from flask import Flask, render_template, request, jsonify


# ──────────────────────────────────────────────
# Initialize Flask App
# ──────────────────────────────────────────────

app = Flask(__name__)

# ──────────────────────────────────────────────
# Load the Saved Model and Vectorizer
# ──────────────────────────────────────────────

MODEL_DIR = os.path.join(os.path.dirname(__file__), 'model')

model_path = os.path.join(MODEL_DIR, 'spam_model.pkl')
vectorizer_path = os.path.join(MODEL_DIR, 'tfidf_vectorizer.pkl')

# Check if model files exist
if not os.path.exists(model_path) or not os.path.exists(vectorizer_path):
    print("[ERROR] Model files not found!")
    print("   Please run 'python model/train_model.py' first.")
    print("   This will train the model and create the necessary files.")
    exit(1)

# Load model and vectorizer from pickle files
with open(model_path, 'rb') as f:
    model = pickle.load(f)
print("[OK] Model loaded successfully!")

with open(vectorizer_path, 'rb') as f:
    tfidf_vectorizer = pickle.load(f)
print("[OK] Vectorizer loaded successfully!")


# ──────────────────────────────────────────────
# Text Preprocessing (same as training!)
# ──────────────────────────────────────────────

def preprocess_text(text):
    """
    IMPORTANT: This must be the EXACT same preprocessing
    used during training! If we clean text differently here,
    the model will get confused because it was trained on
    differently-cleaned text.
    """
    text = text.lower()
    text = re.sub(r'http\S+|www\.\S+', ' url ', text)
    text = re.sub(r'\S+@\S+', ' email ', text)
    text = re.sub(r'\b\d{7,}\b', ' phone ', text)
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# ──────────────────────────────────────────────
# Heuristic Scam/Phishing Signal Detection
# ──────────────────────────────────────────────

def analyze_message_signals(original_text):
    """Detects suspicious patterns that classic spam models can miss."""
    text = original_text.lower()

    signal_patterns = [
        ("Urgent pressure language", r"\b(urgent|immediately|asap|right now|final warning|act now)\b", 12),
        ("Prize or lottery bait", r"\b(winner|won|prize|lottery|jackpot|claim now)\b", 16),
        ("Money promise", r"\b(make money|earn \$?\d+|guaranteed income|double your money)\b", 14),
        ("Account threat", r"\b(account suspended|verify account|security alert|unauthorized login)\b", 16),
        ("Credential request", r"\b(password|otp|pin|cvv|bank details|verify identity)\b", 18),
        ("Link with action", r"(http[s]?://\S+).*(click|verify|login|update)|\b(click here)\b", 14),
        ("Shortened links", r"\b(bit\.ly|tinyurl\.com|rb\.gy|t\.co)\b", 12),
        ("Payment demand", r"\b(pay now|wire transfer|gift card|crypto|bitcoin|usdt)\b", 15),
    ]

    reasons = []
    score = 0

    for reason, pattern, points in signal_patterns:
        if re.search(pattern, text):
            score += points
            reasons.append(reason)

    # High punctuation/emphasis can be suspicious with scam language.
    exclamations = original_text.count("!")
    if exclamations >= 3:
        score += 6
        reasons.append("Excessive urgency punctuation")

    all_caps_words = re.findall(r"\b[A-Z]{4,}\b", original_text)
    if len(all_caps_words) >= 2:
        score += 6
        reasons.append("Aggressive all-caps wording")

    # Keep reasons readable and unique.
    deduped_reasons = []
    for reason in reasons:
        if reason not in deduped_reasons:
            deduped_reasons.append(reason)

    return min(score, 100), deduped_reasons


# ──────────────────────────────────────────────
# Helper: Find Important Words
# ──────────────────────────────────────────────

def get_important_words(text, clean_text, prediction):
    """
    Finds words that most influenced the prediction.

    How it works:
    1. Get the TF-IDF scores for each word in the message
    2. Multiply by the model's learned weights for spam/ham
    3. Return the top contributing words

    This helps users understand WHY a message was flagged.
    """
    # Get TF-IDF representation
    tfidf_vector = tfidf_vectorizer.transform([clean_text])

    # Get feature names and their TF-IDF scores
    feature_names = tfidf_vectorizer.get_feature_names_out()
    tfidf_scores = tfidf_vector.toarray()[0]

    # Get model's log probabilities for the predicted class
    class_idx = prediction  # 0=ham, 1=spam
    log_probs = model.feature_log_prob_[class_idx]

    # Calculate importance: TF-IDF score × model weight
    importance = tfidf_scores * log_probs

    # Get indices of non-zero features (words that appear in the message)
    non_zero = tfidf_scores.nonzero()[0]

    important_words = []
    for idx in non_zero:
        word = feature_names[idx]
        score = abs(importance[idx])
        important_words.append({
            'word': word,
            'score': round(float(score), 4),
            'tfidf': round(float(tfidf_scores[idx]), 4)
        })

    # Sort by importance score (highest first)
    important_words.sort(key=lambda x: x['score'], reverse=True)

    # Return top 10 most important words
    return important_words[:10]


# ──────────────────────────────────────────────
# Routes
# ──────────────────────────────────────────────

@app.route('/')
def home():
    """Serves the frontend HTML page."""
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """
    Prediction API endpoint.

    Expects: POST request with JSON body {"message": "text to check"}
    Returns: JSON with prediction, confidence, and important words

    Example response:
    {
        "prediction": "spam",
        "confidence": 98.5,
        "label": "⚠️ SPAM DETECTED",
        "important_words": [
            {"word": "free", "score": 0.85, "tfidf": 0.45},
            {"word": "winner", "score": 0.72, "tfidf": 0.38}
        ],
        "risk_level": "high"
    }
    """
    try:
        # Get the message from the request
        data = request.get_json()

        if not data or 'message' not in data:
            return jsonify({
                'error': 'No message provided. Send JSON: {"message": "text to check"}'
            }), 400

        original_message = data['message'].strip()

        if len(original_message) == 0:
            return jsonify({
                'error': 'Message cannot be empty.'
            }), 400

        # Step 1: Preprocess the text
        clean_message = preprocess_text(original_message)

        # Step 2: Convert to TF-IDF features
        message_tfidf = tfidf_vectorizer.transform([clean_message])

        # Step 3: Get model prediction (0=ham, 1=spam)
        model_prediction = int(model.predict(message_tfidf)[0])

        # Step 4: Get prediction probabilities
        # predict_proba returns [P(ham), P(spam)]
        probabilities = model.predict_proba(message_tfidf)[0]
        model_spam_prob = float(probabilities[1]) * 100
        model_ham_prob = float(probabilities[0]) * 100

        # Step 5: Heuristic signal analysis for scam/phishing patterns
        signal_score, signal_reasons = analyze_message_signals(original_message)

        # Step 6: Hybrid score combines ML probability + signal evidence
        hybrid_spam_score = (0.72 * model_spam_prob) + (0.28 * signal_score)
        final_prediction = 1 if hybrid_spam_score >= 50 else 0
        confidence = hybrid_spam_score if final_prediction == 1 else max(55.0, model_ham_prob)

        # Step 7: Get important words for explanation
        important_words = get_important_words(
            original_message, clean_message, final_prediction
        )

        # Append human-readable signals to explanations
        for reason in signal_reasons[:5]:
            important_words.append({
                'word': reason,
                'score': round(signal_score / 100, 4),
                'tfidf': round(signal_score / 100, 4),
                'source': 'signal'
            })

        # Step 8: Determine risk level
        if final_prediction == 1:
            if confidence >= 90:
                risk_level = "critical"
            elif confidence >= 75:
                risk_level = "high"
            elif confidence >= 60:
                risk_level = "medium"
            else:
                risk_level = "low"
        else:  # Ham
            risk_level = "safe"

        # Step 9: Create the response
        result = {
            'prediction': 'spam' if final_prediction == 1 else 'ham',
            'confidence': round(confidence, 2),
            'label': 'Potential Scam / Phishing Detected' if final_prediction == 1 else 'Message Looks Safe',
            'important_words': important_words[:12],
            'risk_level': risk_level,
            'preprocessed_text': clean_message,
            'signal_score': round(signal_score, 2),
            'analysis_notes': signal_reasons
        }

        return jsonify(result)

    except Exception as e:
        return jsonify({
            'error': f'Prediction failed: {str(e)}'
        }), 500


# ──────────────────────────────────────────────
# Link Safety Analysis (Enhanced v2)
# ──────────────────────────────────────────────

import math
from collections import Counter

# Trusted domains — these get an instant safe verdict
TRUSTED_DOMAINS = {
    'google.com', 'www.google.com', 'youtube.com', 'www.youtube.com',
    'gmail.com', 'mail.google.com', 'docs.google.com', 'drive.google.com',
    'amazon.com', 'www.amazon.com', 'amazon.in', 'www.amazon.in',
    'facebook.com', 'www.facebook.com', 'instagram.com', 'www.instagram.com',
    'twitter.com', 'x.com', 'linkedin.com', 'www.linkedin.com',
    'github.com', 'www.github.com', 'stackoverflow.com',
    'microsoft.com', 'www.microsoft.com', 'office.com', 'live.com',
    'apple.com', 'www.apple.com', 'icloud.com',
    'netflix.com', 'www.netflix.com', 'spotify.com', 'www.spotify.com',
    'paypal.com', 'www.paypal.com', 'stripe.com',
    'wikipedia.org', 'en.wikipedia.org',
    'reddit.com', 'www.reddit.com', 'old.reddit.com',
    'whatsapp.com', 'web.whatsapp.com',
    'zoom.us', 'slack.com', 'discord.com', 'telegram.org',
    'medium.com', 'notion.so', 'figma.com',
    'cloudflare.com', 'aws.amazon.com', 'azure.microsoft.com',
    'npmjs.com', 'pypi.org', 'vercel.com', 'netlify.com',
    'flipkart.com', 'www.flipkart.com', 'myntra.com',
}

# Known suspicious TLDs
SUSPICIOUS_TLDS = {
    '.xyz', '.top', '.club', '.work', '.buzz', '.gq', '.ml', '.cf', '.ga', '.tk',
    '.rest', '.fit', '.cam', '.icu', '.monster', '.quest', '.click', '.link',
    '.surf', '.win', '.bid', '.loan', '.racing', '.review', '.stream', '.download',
    '.party', '.science', '.cricket', '.date', '.faith', '.accountant', '.gdn',
    '.men', '.trade', '.webcam', '.christmas', '.zip', '.mov', '.php',
}

# URL shorteners
URL_SHORTENERS = {
    'bit.ly', 'tinyurl.com', 't.co', 'rb.gy', 'cutt.ly', 'shorturl.at',
    'is.gd', 'v.gd', 'ow.ly', 'buff.ly', 'adf.ly', 'bc.vc', 'j.mp',
    'goo.gl', 'soo.gd', 'clck.ru', 'rebrand.ly', 'bl.ink', 'tiny.cc',
    'tly.to', 'short.io', 'snip.ly', 'lnkd.in', 'surl.li', 'shrtco.de',
}

# Expanded brand typosquatting with homoglyph variants (0/O, 1/l/I, rn/m)
BRAND_TARGETS = {
    'google':    ['gogle', 'googel', 'g00gle', 'gooogle', 'googl', 'go0gle', 'goog1e', 'googie', 'g0ogle'],
    'amazon':    ['amaz0n', 'amazom', 'amazn', 'arnazon', 'amazone', 'arnaz0n', 'armazom', 'arnazan'],
    'paypal':    ['paypa1', 'paypai', 'paypaI', 'peypal', 'paypl', 'paypol', 'paypa-l', 'paypaI'],
    'apple':     ['app1e', 'appie', 'appIe', 'aple', 'applee', 'appl3', 'apple-id', 'app-le'],
    'microsoft': ['micros0ft', 'mircosoft', 'microsft', 'microsoftt', 'micr0soft', 'rnicrosoft', 'micosoft'],
    'netflix':   ['netffix', 'netf1ix', 'netfiix', 'nettflix', 'netfl1x', 'net-flix', 'netfllx'],
    'facebook':  ['faceb00k', 'facebbok', 'faceboook', 'facebok', 'facebo0k', 'fac3book', 'facebook-login'],
    'instagram': ['1nstagram', 'instagran', 'lnstagram', 'instagrem', 'instaqram', 'lnstaqram'],
    'whatsapp':  ['whatsap', 'whatssapp', 'watsapp', 'whatsaap', 'whats-app', 'vvhatsapp', 'whatapp'],
    'twitter':   ['twltter', 'twiter', 'tw1tter', 'twiitter', 'tvvitter'],
    'linkedin':  ['1inkedin', 'linkedln', 'linkdin', 'l1nkedin', 'linkediin'],
    'snapchat':  ['snapchet', 'snapchot', 'snapch4t', 'snpchat'],
    'chase':     ['chas3', 'chasse', 'chas-e', 'chase-bank'],
    'wellsfargo':['we11sfargo', 'wellsfarg0', 'wellsfarqo'],
    'citibank':  ['c1tibank', 'citlbank', 'citibenk'],
    'bankofamerica': ['bankofarnerica', 'bank0famerica', 'bankofarnerica'],
    'dhl':       ['dh1', 'dhll', 'd-h-l'],
    'fedex':     ['f3dex', 'fed3x', 'fedx'],
    'usps':      ['us-ps', 'usps-delivery', 'usp5'],
}

# Homoglyph pairs for entropy-adjacent detection
HOMOGLYPHS = {'0': 'o', '1': 'l', '5': 's', '3': 'e', '4': 'a', '8': 'b', '|': 'l'}


def calc_entropy(text):
    """Shannon entropy — random-looking strings score high."""
    if not text:
        return 0
    freq = Counter(text)
    length = len(text)
    return -sum((c / length) * math.log2(c / length) for c in freq.values())


def analyze_link(url_string):
    """Enhanced URL analysis with 15+ heuristic checks."""
    findings = []
    score = 0

    url = url_string.strip()
    if not url.startswith(('http://', 'https://', 'data:', 'javascript:')):
        url = 'http://' + url

    # Block dangerous URI schemes immediately
    if url.lower().startswith(('javascript:', 'data:')):
        return {
            'verdict': 'dangerous', 'score': 100, 'risk_level': 'critical',
            'findings': [{'type': 'scheme', 'label': 'Dangerous URI scheme', 'detail': 'javascript: and data: URIs can execute malicious code', 'severity': 'danger'}],
            'domain_info': {'domain': 'N/A', 'hostname': '', 'tld': '', 'path': '', 'scheme': url.split(':')[0], 'subdomains': 0}
        }

    try:
        parsed = urlparse(url)
    except Exception:
        return {
            'verdict': 'suspicious', 'score': 50, 'risk_level': 'medium',
            'findings': [{'type': 'error', 'label': 'Invalid URL', 'detail': 'Could not parse URL structure', 'severity': 'warning'}],
            'domain_info': {'domain': url_string, 'tld': 'unknown'}
        }

    hostname = (parsed.hostname or '').lower()
    path = parsed.path.lower()
    full_url_lower = url.lower()
    parts = hostname.split('.') if hostname else []
    subdomain_count = max(0, len(parts) - 2)

    # ── TRUSTED DOMAIN EARLY EXIT ──
    if hostname in TRUSTED_DOMAINS:
        return {
            'verdict': 'safe', 'score': 0, 'risk_level': 'safe',
            'findings': [
                {'type': 'trusted', 'label': 'Verified trusted domain', 'detail': f'{hostname} is a well-known legitimate website', 'severity': 'safe'},
                {'type': 'protocol', 'label': f'{"HTTPS" if parsed.scheme == "https" else "HTTP"} connection', 'detail': 'Encrypted connection' if parsed.scheme == 'https' else 'Unencrypted but trusted domain', 'severity': 'safe' if parsed.scheme == 'https' else 'warning'}
            ],
            'domain_info': {'full_url': url, 'domain': '.'.join(parts[-2:]) if len(parts) >= 2 else hostname, 'hostname': hostname, 'tld': '.' + parts[-1] if parts else '', 'path': parsed.path or '/', 'scheme': parsed.scheme, 'subdomains': subdomain_count}
        }

    # Also check if it's a subdomain of a trusted domain
    main_domain = '.'.join(parts[-2:]) if len(parts) >= 2 else hostname
    if main_domain in TRUSTED_DOMAINS:
        return {
            'verdict': 'safe', 'score': 0, 'risk_level': 'safe',
            'findings': [
                {'type': 'trusted', 'label': 'Subdomain of trusted domain', 'detail': f'{main_domain} is a well-known legitimate website', 'severity': 'safe'},
            ],
            'domain_info': {'full_url': url, 'domain': main_domain, 'hostname': hostname, 'tld': '.' + parts[-1] if parts else '', 'path': parsed.path or '/', 'scheme': parsed.scheme, 'subdomains': subdomain_count}
        }

    # ── Check 1: HTTPS vs HTTP ──
    if parsed.scheme == 'http':
        score += 10
        findings.append({'type': 'protocol', 'label': 'No HTTPS encryption', 'detail': 'Connection is unencrypted — data can be intercepted', 'severity': 'warning'})
    else:
        findings.append({'type': 'protocol', 'label': 'HTTPS enabled', 'detail': 'Connection is encrypted', 'severity': 'safe'})

    # ── Check 2: IP-based URL ──
    if re.match(r'^(\d{1,3}\.){3}\d{1,3}$', hostname):
        score += 25
        findings.append({'type': 'ip_url', 'label': 'IP address instead of domain', 'detail': f'Uses raw IP ({hostname}) — legitimate sites use domain names', 'severity': 'danger'})

    # ── Check 3: Suspicious TLD ──
    for tld in SUSPICIOUS_TLDS:
        if hostname.endswith(tld):
            score += 15
            findings.append({'type': 'tld', 'label': f'Suspicious TLD: {tld}', 'detail': 'This domain extension is commonly abused in phishing', 'severity': 'danger'})
            break

    # ── Check 4: URL Shortener ──
    for shortener in URL_SHORTENERS:
        if hostname == shortener or hostname.endswith('.' + shortener):
            score += 12
            findings.append({'type': 'shortener', 'label': f'URL shortener: {shortener}', 'detail': 'Shortened URLs hide the real destination', 'severity': 'warning'})
            break

    # ── Check 5: Typosquatting / Brand impersonation ──
    typo_found = False
    for brand, typos in BRAND_TARGETS.items():
        if typo_found:
            break
        for typo in typos:
            if typo in hostname:
                score += 30
                findings.append({'type': 'typosquat', 'label': f'Possible {brand.title()} impersonation', 'detail': f'Domain contains "{typo}" — likely mimicking {brand.title()}', 'severity': 'danger'})
                typo_found = True
                break

    # ── Check 6: Brand in subdomain but not main domain ──
    if not typo_found and len(parts) >= 3:
        brand_names = list(BRAND_TARGETS.keys()) + ['bank', 'secure', 'login', 'support', 'help']
        for brand in brand_names:
            if brand in parts[0] and brand not in main_domain:
                score += 22
                findings.append({'type': 'brand_subdomain', 'label': f'Brand name "{brand}" in subdomain', 'detail': f'"{brand}" appears as a subdomain, not the real domain — common phishing tactic', 'severity': 'danger'})
                break

    # ── Check 7: Excessive subdomains ──
    if subdomain_count >= 3:
        score += 12
        findings.append({'type': 'subdomains', 'label': f'{subdomain_count} subdomain levels', 'detail': 'Excessive subdomains are used to confuse users', 'severity': 'warning'})

    # ── Check 8: Suspicious keywords in URL ──
    danger_keywords = [
        ('login', 'Login/signin page'), ('verify', 'Verification bait'),
        ('secure', 'False security claim'), ('update', 'Fake update prompt'),
        ('confirm', 'Confirmation phishing'), ('suspend', 'Suspension threat'),
        ('unlock', 'Account unlock bait'), ('password', 'Password harvesting'),
        ('wallet', 'Crypto wallet phishing'), ('signin', 'Fake sign-in page'),
        ('banking', 'Banking phishing'), ('recover', 'Account recovery scam'),
        ('expired', 'Expiration urgency'), ('invoice', 'Fake invoice'),
        ('alert', 'Fake alert page'), ('reward', 'Reward/prize bait'),
    ]
    keyword_hits = []
    for kw, desc in danger_keywords:
        if kw in full_url_lower:
            keyword_hits.append(kw)
            if len(keyword_hits) <= 3:
                findings.append({'type': 'keyword', 'label': f'Suspicious keyword: "{kw}"', 'detail': desc, 'severity': 'warning'})
    if keyword_hits:
        score += min(len(keyword_hits) * 7, 21)

    # ── Check 9: Dangerous file extensions ──
    dangerous_exts = ['.exe', '.zip', '.scr', '.bat', '.cmd', '.msi', '.js', '.vbs', '.ps1', '.apk', '.dmg', '.iso', '.rar', '.7z']
    for ext in dangerous_exts:
        if path.endswith(ext):
            score += 20
            findings.append({'type': 'file_ext', 'label': f'Dangerous file type: {ext}', 'detail': 'URL points to a potentially harmful download', 'severity': 'danger'})
            break

    # ── Check 10: Double file extensions (.pdf.exe) ──
    path_parts = path.split('/')[-1] if '/' in path else path
    if path_parts.count('.') >= 2:
        exts = re.findall(r'\.\w+', path_parts)
        if len(exts) >= 2 and exts[-1] in ['.exe', '.scr', '.bat', '.cmd', '.js', '.vbs']:
            score += 25
            findings.append({'type': 'double_ext', 'label': f'Double extension: {"".join(exts)}', 'detail': 'Disguised executable — pretending to be a safe file type', 'severity': 'danger'})

    # ── Check 11: Long URL ──
    if len(url) > 200:
        score += 8
        findings.append({'type': 'length', 'label': 'Unusually long URL', 'detail': f'{len(url)} chars — long URLs can hide malicious content', 'severity': 'warning'})

    # ── Check 12: @ symbol ──
    if '@' in parsed.netloc:
        score += 22
        findings.append({'type': 'at_sign', 'label': '@ symbol in URL', 'detail': 'Tricks browsers into ignoring everything before @', 'severity': 'danger'})

    # ── Check 13: Suspicious port ──
    if parsed.port and parsed.port not in (80, 443, 8080, 8443):
        score += 12
        findings.append({'type': 'port', 'label': f'Unusual port: {parsed.port}', 'detail': 'Non-standard port — legitimate sites use standard ports', 'severity': 'warning'})

    # ── Check 14: Punycode / IDN domain ──
    if 'xn--' in hostname:
        score += 18
        findings.append({'type': 'punycode', 'label': 'Internationalized domain (punycode)', 'detail': 'Domain uses non-ASCII characters that can mimic trusted sites', 'severity': 'danger'})

    # ── Check 15: High entropy domain (random-looking) ──
    domain_without_tld = parts[0] if parts else ''
    if len(domain_without_tld) > 6:
        entropy = calc_entropy(domain_without_tld)
        if entropy > 3.5:
            score += 10
            findings.append({'type': 'entropy', 'label': 'Random-looking domain name', 'detail': f'Domain "{domain_without_tld}" has high randomness (entropy: {entropy:.1f}) — may be auto-generated', 'severity': 'warning'})

    # ── Check 16: Hyphens abuse ──
    if hostname.count('-') >= 3:
        score += 10
        findings.append({'type': 'hyphens', 'label': 'Excessive hyphens in domain', 'detail': f'{hostname.count("-")} hyphens — legitimate domains rarely use many hyphens', 'severity': 'warning'})

    # Add safe finding if clean
    if score == 0:
        findings.insert(0, {'type': 'clean', 'label': 'No known threats detected', 'detail': 'URL structure appears normal and safe', 'severity': 'safe'})
    elif score <= 10 and parsed.scheme == 'https':
        findings.insert(0, {'type': 'mostly_clean', 'label': 'Low risk — minor concerns only', 'detail': 'URL is likely safe with minor issues noted', 'severity': 'safe'})

    score = min(score, 100)

    if score >= 60:
        risk_level, verdict = 'critical', 'dangerous'
    elif score >= 40:
        risk_level, verdict = 'high', 'suspicious'
    elif score >= 20:
        risk_level, verdict = 'medium', 'caution'
    elif score > 0:
        risk_level, verdict = 'low', 'mostly_safe'
    else:
        risk_level, verdict = 'safe', 'safe'

    tld = '.' + parts[-1] if parts else ''

    return {
        'verdict': verdict, 'score': score, 'risk_level': risk_level,
        'findings': findings[:12],
        'domain_info': {
            'full_url': url, 'domain': main_domain, 'hostname': hostname,
            'tld': tld, 'path': parsed.path or '/', 'scheme': parsed.scheme,
            'subdomains': subdomain_count
        }
    }


@app.route('/check-link', methods=['POST'])
def check_link():
    """Link Safety API endpoint."""
    try:
        data = request.get_json()
        if not data or 'url' not in data:
            return jsonify({'error': 'No URL provided.'}), 400
        url_string = data['url'].strip()
        if not url_string:
            return jsonify({'error': 'URL cannot be empty.'}), 400
        if len(url_string) > 2000:
            return jsonify({'error': 'URL too long. Max 2000 characters.'}), 400
        return jsonify(analyze_link(url_string))
    except Exception as e:
        return jsonify({'error': f'Link analysis failed: {str(e)}'}), 500


# ──────────────────────────────────────────────
# Run the Server
# ──────────────────────────────────────────────

if __name__ == '__main__':
    print("\n" + "=" * 55)
    print("SmartShield AI - Server Starting")
    print("=" * 55)
    print("Open http://127.0.0.1:5000 in your browser")
    print("API endpoints:")
    print("  POST /predict     — Message analysis")
    print("  POST /check-link  — Link safety check (v2)")
    print("=" * 55 + "\n")

    app.run(debug=True, host='127.0.0.1', port=5000)

