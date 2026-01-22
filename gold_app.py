from flask import Flask, request, render_template
import numpy as np
import joblib

app = Flask(__name__)

# Load the trained model and scaler
model = joblib.load("gold_price_rf_model.pkl")
scaler = joblib.load("gold_price_scaler.pkl")

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    if request.method == "POST":
        try:
            # Collect form inputs
            spx = float(request.form.get("spx", 0))
            uso = float(request.form.get("uso", 0))
            slv = float(request.form.get("slv", 0))
            eurusd = float(request.form.get("eurusd", 0))

            # Prepare input for model
            input_data = np.array([[spx, uso, slv, eurusd]])
            scaled_input = scaler.transform(input_data)

            # Predict gold price
            prediction = model.predict(scaled_input)[0]
        except Exception as e:
            prediction = f"Error: {e}"

    return render_template("gold_index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)