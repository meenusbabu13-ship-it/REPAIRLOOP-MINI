from pathlib import Path
import sqlite3
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify
from flask_cors import CORS
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / 'backend' / 'repairloop.db'
CSV = ROOT / 'datasets' / 'repair_cases.csv'
app = Flask(__name__)
CORS(app)

def connect():
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    return con

def init_db():
    with connect() as con:
        con.execute('''CREATE TABLE IF NOT EXISTS devices (
            id INTEGER PRIMARY KEY AUTOINCREMENT, owner_name TEXT NOT NULL,
            device_type TEXT NOT NULL, brand TEXT NOT NULL, model TEXT NOT NULL,
            age_years REAL NOT NULL, condition_text TEXT NOT NULL,
            fault_description TEXT NOT NULL, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)''')
        con.commit()

CASE_DF = pd.read_csv(CSV).fillna('')
CASES = CASE_DF.to_dict(orient='records')
VECTORIZER = TfidfVectorizer(stop_words='english', ngram_range=(1, 2))
MATRIX = VECTORIZER.fit_transform([x['fault_description'] for x in CASES])

def similar_cases(description, limit=3):
    scores = cosine_similarity(VECTORIZER.transform([description]), MATRIX).flatten()
    indices = scores.argsort()[::-1][:limit]
    return [{'fault_description': CASES[i]['fault_description'],
             'fault_category': CASES[i]['fault_category'],
             'repair_cost_inr': int(CASES[i]['repair_cost_inr']),
             'similarity': round(float(scores[i]), 3)} for i in indices]

def estimate_cost(category, age):
    costs = [int(x['repair_cost_inr']) for x in CASES if x['fault_category'] == category]
    average = float(np.mean(costs)) if costs else 2000
    return round((average * (1 + min(max(age, 0), 10) * 0.015)) / 100) * 100

@app.get('/api/health')
def health():
    return jsonify({'status': 'ok', 'message': 'REPAIRLOOP MINI API is running'})

@app.get('/api/devices')
def devices():
    with connect() as con:
        rows = con.execute('SELECT * FROM devices ORDER BY id DESC').fetchall()
    return jsonify([dict(r) for r in rows])

@app.post('/api/devices')
def add_device():
    d = request.get_json(silent=True) or {}
    fields = ['owner_name','device_type','brand','model','age_years','condition_text','fault_description']
    if any(d.get(k) in (None, '') for k in fields):
        return jsonify({'error': 'Please complete all device fields.'}), 400
    try:
        age = float(d['age_years'])
        if not 0 <= age <= 30: raise ValueError()
    except (ValueError, TypeError):
        return jsonify({'error': 'Age must be a number from 0 to 30.'}), 400
    with connect() as con:
        cur = con.execute('''INSERT INTO devices
            (owner_name,device_type,brand,model,age_years,condition_text,fault_description)
            VALUES (?,?,?,?,?,?,?)''', (d['owner_name'].strip(), d['device_type'], d['brand'].strip(),
            d['model'].strip(), age, d['condition_text'], d['fault_description'].strip()))
        con.commit()
        new_id = cur.lastrowid
    return jsonify({'message': 'Device registered.', 'id': new_id}), 201

@app.post('/api/analyse')
def analyse():
    d = request.get_json(silent=True) or {}
    description = str(d.get('fault_description', '')).strip()
    if len(description) < 5:
        return jsonify({'error': 'Describe the fault in at least 5 characters.'}), 400
    try:
        age = float(d.get('age_years', 1))
        replacement = float(d.get('replacement_price', 25000))
        if age < 0 or replacement <= 0: raise ValueError()
    except (ValueError, TypeError):
        return jsonify({'error': 'Enter a valid device age and replacement price.'}), 400
    matches = similar_cases(description)
    category = matches[0]['fault_category']
    estimate = estimate_cost(category, age)
    if estimate <= replacement * 0.4:
        recommendation = 'Repair'
        reason = 'The sample-based repair estimate is below 40% of the entered replacement price. Consider repair after a technician checks the device.'
    else:
        recommendation = 'Consider replacement'
        reason = 'The sample-based repair estimate is above 40% of the entered replacement price. Compare condition and remaining useful life before deciding.'
    return jsonify({'fault_category': category, 'estimated_repair_cost_inr': estimate,
        'replacement_price_inr': round(replacement), 'recommendation': recommendation,
        'explanation': reason, 'similar_cases': matches,
        'notice': 'Demonstration only. Uses synthetic data and indicative calculations; not a professional diagnosis or real quotation.'})

@app.get('/api/dashboard')
def dashboard():
    with connect() as con:
        total = con.execute('SELECT COUNT(*) AS n FROM devices').fetchone()['n']
        types = con.execute('SELECT device_type AS label, COUNT(*) AS value FROM devices GROUP BY device_type').fetchall()
    return jsonify({'total_devices': total, 'device_types': [dict(x) for x in types], 'sample_repair_cases': len(CASES)})

if __name__ == '__main__':
    init_db()
    print('API running at http://127.0.0.1:5000')
    app.run(debug=True, port=5000, use_reloader=False)
