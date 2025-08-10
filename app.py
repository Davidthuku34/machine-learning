from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load your trained model (no scaler)
with open('models/logistic regression_model.pkl', 'rb') as f:
    model = pickle.load(f)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get input values from the form
        gene_values = [
            float(request.form['gene1']),
            float(request.form['gene2']),
            float(request.form['gene3']),
            float(request.form['gene4']),
            float(request.form['gene5']),
        ]

        # Predict without scaling
        pred = model.predict([gene_values])[0]
        prediction_label = "Positive" if pred == 1 else "Negative"

        return render_template("result.html", prediction=prediction_label, genes=gene_values)

    except Exception as e:
        return f"Error: {e}", 400

# This is what gunicorn will look for
if __name__ == "__main__":
    app.run(debug=False, host='0.0.0.0', port=5000)
