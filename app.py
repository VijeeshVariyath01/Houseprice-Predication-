from flask import Flask, request, render_template_string
import pandas as pd
import joblib
import os

app = Flask(__name__)

# The model file must be in the same folder as this app.py file.
MODEL_PATH = os.path.join(os.path.dirname(__file__), "best_house_price_model.joblib")
model = joblib.load(MODEL_PATH)

# Features from your Housing_Price.csv dataset.
NUMERIC_FEATURES = ["area", "bedrooms", "bathrooms", "stories", "parking"]
CATEGORICAL_FEATURES = [
    "mainroad", "guestroom", "basement", "hotwaterheating",
    "airconditioning", "prefarea", "furnishingstatus"
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

HTML = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>House Price Prediction</title>
  <style>
    body { font-family: Arial, sans-serif; background: #f4f6f9; margin: 0; padding: 30px 15px; }
    .container { max-width: 720px; margin: auto; background: white; padding: 28px;
                 border-radius: 12px; box-shadow: 0 3px 18px #0001; }
    h1 { color: #183153; margin-top: 0; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 16px; }
    label { display: block; font-weight: bold; margin-bottom: 6px; }
    input, select { width: 100%; box-sizing: border-box; padding: 10px; border: 1px solid #ccd3dd;
                    border-radius: 6px; background: white; }
    button { margin-top: 22px; padding: 12px 22px; background: #1769aa; color: white;
             border: 0; border-radius: 6px; cursor: pointer; font-size: 16px; }
    .result { margin-top: 22px; padding: 15px; background: #eaf7ed; border-radius: 8px; }
    .error { margin-top: 22px; padding: 15px; background: #fdecec; border-radius: 8px; color: #9b1c1c; }
    .hint { color: #596579; font-size: 14px; }
  </style>
</head>
<body>
<div class="container">
  <h1>House Price Prediction</h1>
  <p class="hint">Enter the house details to estimate its price using the trained machine-learning model.</p>
  <form method="post">
    <div class="grid">
      <div><label for="area">Area</label><input id="area" name="area" type="number" min="1" required></div>
      <div><label for="bedrooms">Bedrooms</label><input id="bedrooms" name="bedrooms" type="number" min="0" required></div>
      <div><label for="bathrooms">Bathrooms</label><input id="bathrooms" name="bathrooms" type="number" min="0" required></div>
      <div><label for="stories">Stories</label><input id="stories" name="stories" type="number" min="1" required></div>
      <div><label for="parking">Parking spaces</label><input id="parking" name="parking" type="number" min="0" required></div>
      <div><label for="mainroad">Main road</label><select id="mainroad" name="mainroad"><option>yes</option><option>no</option></select></div>
      <div><label for="guestroom">Guest room</label><select id="guestroom" name="guestroom"><option>yes</option><option>no</option></select></div>
      <div><label for="basement">Basement</label><select id="basement" name="basement"><option>yes</option><option>no</option></select></div>
      <div><label for="hotwaterheating">Hot water heating</label><select id="hotwaterheating" name="hotwaterheating"><option>yes</option><option>no</option></select></div>
      <div><label for="airconditioning">Air conditioning</label><select id="airconditioning" name="airconditioning"><option>yes</option><option>no</option></select></div>
      <div><label for="prefarea">Preferred area</label><select id="prefarea" name="prefarea"><option>yes</option><option>no</option></select></div>
      <div><label for="furnishingstatus">Furnishing status</label>
        <select id="furnishingstatus" name="furnishingstatus">
          <option>furnished</option><option>semi-furnished</option><option>unfurnished</option>
        </select>
      </div>
    </div>
    <button type="submit">Predict House Price</button>
  </form>
  {% if prediction is not none %}
    <div class="result"><strong>Predicted house price:</strong> {{ "{:,.2f}".format(prediction) }} <br>
    <span class="hint">Price is shown in the same units as the training dataset.</span></div>
  {% endif %}
  {% if error %}<div class="error">{{ error }}</div>{% endif %}
</div>
</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    error = None

    if request.method == "POST":
        try:
            row = {}
            for feature in NUMERIC_FEATURES:
                row[feature] = float(request.form[feature])
            for feature in CATEGORICAL_FEATURES:
                row[feature] = request.form[feature]

            # Keep the same column order used during model training.
            input_df = pd.DataFrame([row], columns=FEATURES)
            prediction = float(model.predict(input_df)[0])
        except Exception as exc:
            error = f"Could not make prediction: {exc}"

    return render_template_string(HTML, prediction=prediction, error=error)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
