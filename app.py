import os
import re
import io
import csv
import sqlite3
import joblib
from datetime import datetime
from flask import Flask, request, jsonify, render_template, redirect, url_for, session

# NLTK imports
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer

app = Flask(__name__)
app.secret_key = 'super-secret-key-for-fake-news-detector'

# Database configuration
DATABASE = 'history.db'

def get_db():
    """Establishes database connection."""
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """Initializes the database schema."""
    with get_db() as conn:
        conn.execute('''
            CREATE TABLE IF NOT EXISTS checks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT NOT NULL,
                text_snippet TEXT NOT NULL,
                prediction TEXT NOT NULL,
                confidence REAL NOT NULL,
                timestamp TEXT NOT NULL
            )
        ''')
        conn.commit()

# Ensure NLTK resources are available
print("Ensuring NLTK resources are downloaded...")
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)

# Load the saved model and vectorizer at startup
MODEL_PATH = 'logistic_regression_model.joblib'
VECTORIZER_PATH = 'tfidf_vectorizer.joblib'

if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTORIZER_PATH):
    raise FileNotFoundError(
        f"Saved model files not found. Make sure {MODEL_PATH} and {VECTORIZER_PATH} exist."
    )

print("Loading model and vectorizer...")
model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)
print("Model and vectorizer loaded successfully!")

# Initialize database
init_db()

# Initialize stemmer and stopwords
stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    """
    NLP Preprocessing pipeline matching fake_news_detector.py
    """
    if not isinstance(text, str):
        return ""
    
    # Lowercase
    text = text.lower()
    
    # Remove punctuation, numbers, and special characters
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # Tokenize text
    tokens = word_tokenize(text)
    
    # Remove stopwords and apply Porter Stemming
    cleaned_tokens = [stemmer.stem(word) for word in tokens if word not in stop_words]
    
    return " ".join(cleaned_tokens)

# ==========================================
# AUTHENTICATION ROUTES
# ==========================================
@app.route('/login', methods=['GET', 'POST'])
def login():
    """Accepts any credentials to simulate login."""
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')
        
        if email and password:
            session['email'] = email
            return redirect(url_for('home'))
        
    return render_template('login.html')

@app.route('/logout')
def logout():
    """Clears the logged-in session."""
    session.pop('email', None)
    return redirect(url_for('login'))

# ==========================================
# MAIN ROUTE & API
# ==========================================
@app.route('/')
def home():
    """Serves the dashboard page if logged in."""
    if 'email' not in session:
        return redirect(url_for('login'))
    return render_template('index.html', email=session['email'])

@app.route('/api/stats', methods=['GET'])
def get_stats():
    """Returns static model stats from the WELFake dataset evaluation."""
    if 'email' not in session:
        return jsonify({"error": "Unauthorized"}), 401
    return jsonify({
        "accuracy": 94.90,
        "precision": 94.69,
        "recall": 95.43,
        "f1_score": 95.06,
        "dataset_size": 72134,
        "model_type": "Logistic Regression"
    })

@app.route('/api/predict', methods=['POST'])
def predict():
    """
    Accepts JSON input, logs prediction into history database,
    calculates word influence scores, and returns results.
    """
    if 'email' not in session:
        return jsonify({"error": "Unauthorized"}), 401
    
    data = request.get_json()
    if not data or 'text' not in data:
        return jsonify({"error": "Missing 'text' field"}), 400
    
    raw_text = data['text']
    if not raw_text.strip():
        return jsonify({"error": "Text cannot be empty"}), 400
    
    # Preprocess and Vectorize
    cleaned_text = preprocess_text(raw_text)
    features = vectorizer.transform([cleaned_text])
    
    # Classify
    prediction = int(model.predict(features)[0])
    probabilities = model.predict_proba(features)[0]
    
    confidence = float(probabilities[prediction]) * 100.0
    label = "REAL" if prediction == 1 else "FAKE"
    
    # Calculate word weights for highlighting
    coo = features.tocoo()
    feature_names = vectorizer.get_feature_names_out()
    
    word_weights = []
    for col, val in zip(coo.col, coo.data):
        feature_word = feature_names[col]
        # In Logistic Regression, positive coef pushes to class 1 (REAL), negative to class 0 (FAKE)
        coef = model.coef_[0][col]
        weight = float(coef * val)
        word_weights.append({
            "word": feature_word,
            "weight": weight
        })
    
    # Sort by absolute weight descending and take top 10
    word_weights = sorted(word_weights, key=lambda x: abs(x['weight']), reverse=True)[:10]
    
    # Save check history to database
    email = session['email']
    text_snippet = raw_text[:100] + ('...' if len(raw_text) > 100 else '')
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    
    try:
        with get_db() as conn:
            conn.execute('''
                INSERT INTO checks (email, text_snippet, prediction, confidence, timestamp)
                VALUES (?, ?, ?, ?, ?)
            ''', (email, text_snippet, label, round(confidence, 2), timestamp))
            conn.commit()
    except Exception as e:
        print(f"Database insertion failed: {e}")
    
    return jsonify({
        "prediction": label,
        "confidence": round(confidence, 2),
        "influential_words": word_weights
    })

@app.route('/api/predict-batch', methods=['POST'])
def predict_batch():
    """
    Accepts an uploaded CSV file with a 'text' column, processes each row,
    and returns a JSON array of predictions.
    """
    if 'email' not in session:
        return jsonify({"error": "Unauthorized"}), 401
        
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
        
    file = request.files['file']
    if not file.filename.endswith('.csv'):
        return jsonify({"error": "Only CSV files are allowed"}), 400
        
    try:
        stream = io.StringIO(file.stream.read().decode("utf-8"), newline=None)
        reader = csv.DictReader(stream)
        
        if 'text' not in reader.fieldnames:
            return jsonify({"error": "CSV must contain a 'text' column"}), 400
            
        results = []
        for row in reader:
            raw_text = row.get('text', '')
            if not raw_text.strip():
                continue
                
            cleaned_text = preprocess_text(raw_text)
            features = vectorizer.transform([cleaned_text])
            prediction = int(model.predict(features)[0])
            probabilities = model.predict_proba(features)[0]
            confidence = float(probabilities[prediction]) * 100.0
            label = "REAL" if prediction == 1 else "FAKE"
            
            text_snippet = raw_text[:100] + ('...' if len(raw_text) > 100 else '')
            results.append({
                "text_snippet": text_snippet,
                "prediction": label,
                "confidence": round(confidence, 2)
            })
            
        return jsonify(results)
    except Exception as e:
        return jsonify({"error": f"Error parsing CSV: {str(e)}"}), 500

@app.route('/api/history', methods=['GET'])
def get_history():
    """Returns prediction check logs for the current logged-in user."""
    if 'email' not in session:
        return jsonify({"error": "Unauthorized"}), 401
    
    email = session['email']
    try:
        with get_db() as conn:
            cursor = conn.execute('''
                SELECT text_snippet, prediction, confidence, timestamp 
                FROM checks 
                WHERE email = ? 
                ORDER BY id DESC 
                LIMIT 20
            ''', (email,))
            rows = cursor.fetchall()
            
            history = [
                {
                    "text_snippet": row["text_snippet"],
                    "prediction": row["prediction"],
                    "confidence": row["confidence"],
                    "timestamp": row["timestamp"]
                }
                for row in rows
            ]
        return jsonify(history)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
