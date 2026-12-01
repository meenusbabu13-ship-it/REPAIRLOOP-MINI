# REPAIRLOOP-MINI
A beginner-friendly mini prototype using React, Tailwind CSS, Flask, SQLite, scikit-learn TF-IDF/cosine similarity and Plotly.

## Features
- Register smartphones and laptops.
- Store device records in SQLite.
- Retrieve similar synthetic repair cases using TF-IDF and cosine similarity.
- Show indicative repair cost based on synthetic sample records.
- Compare repair estimate with replacement price using a transparent 40% demo rule.
- Show device counts with Plotly.

**Important:** The CSV contains synthetic examples. Prices and recommendations are not real market data, professional diagnosis or guaranteed advice.

## Run backend
```bash
cd backend
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Windows CMD: .venv\Scripts\activate.bat
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python app.py
```
Backend: http://127.0.0.1:5000

## Run frontend (open a second terminal)
```bash
cd frontend
npm install
npm run dev
```
Open the URL printed by Vite, normally http://localhost:5173.

## Folder guide
- `backend/app.py`: Flask API, SQLite operations, TF-IDF retrieval and demo recommendation.
- `datasets/repair_cases.csv`: synthetic sample repair cases.
- `frontend/src/App.jsx`: React screens and API calls.
- `frontend/src/index.css`: Tailwind directives and base CSS.
- `frontend/src/main.jsx`: React entry point.
- `frontend/package.json`: frontend dependencies and commands.
