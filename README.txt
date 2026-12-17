# House Price Prediction – Render deployment files

This folder contains the Flask application and dependencies for the user's
Housing_Price.csv project.

## Required model file
After running the Google Colab notebook through model training, download
`best_house_price_model.joblib` and copy it into this same folder.

The folder must contain:
- app.py
- requirements.txt
- best_house_price_model.joblib

## Run locally (optional)
pip install -r requirements.txt
python app.py

## Render settings
- Runtime: Python 3
- Build command: pip install -r requirements.txt
- Start command: gunicorn app:app

The app expects these features from Housing_Price.csv:
area, bedrooms, bathrooms, stories, mainroad, guestroom, basement,
hotwaterheating, airconditioning, parking, prefarea, furnishingstatus.

IMPORTANT: scikit-learn models are version-sensitive. If Render reports a
scikit-learn version warning/error when loading the model, print the
scikit-learn version in Colab (`import sklearn; print(sklearn.__version__)`)
and pin that exact version in requirements.txt, e.g. scikit-learn==1.x.y.
