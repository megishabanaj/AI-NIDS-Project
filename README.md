# AI Network Intrusion Detection System (NIDS)

## Overview
This project uses Machine Learning (Random Forest) to detect network attacks using the CICIDS2017 dataset. It includes a full data pipeline (preprocessing, EDA, training, evaluation) and a live Flask web dashboard to simulate real-time network traffic monitoring.

## Results
- **Model:** Random Forest Classifier
- **Accuracy:** 99.85%
- **Dataset:** 2.57 million network flows (CICIDS2017)

## How to Run
1. Activate the virtual environment: `.\.venv\Scripts\Activate.ps1`
2. Install dependencies: `pip install -r requirements.txt`
3. Start the web dashboard: `python src\app.py`
4. Open `http://127.0.0.1:5000` in your browser.

## Project Structure
- `src/`: Python scripts for data processing, training, and the Flask app.
- `models/`: Saved AI models and scalers.
- `data/`: Cleaned dataset.
- `templates/`: HTML/CSS for the web dashboard.