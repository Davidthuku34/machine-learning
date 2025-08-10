from flask import Flask, render_template, request
import pickle
import numpy as np
import csv
import os

app = Flask(__name__)

# Load models once when app starts
with open('models/logistic regression_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('models/scaler data.pkl', 'rb') as f:
    scaler = pickle.load(f)

LOG_FILE = 'logs.csv'

# Ensure log file has headers if it doesn't exist
if not os.path.isfile(LOG_FILE):
    with open(LOG_FILE, 'w', newline='') as f:
        writer = csv.writer(f)
        headers = ['gene1', 'gene2', 'gene3', 'gene4', 'gene5', 'prediction']
        writer.writerow(headers)


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get gene expression values from form as floats
        gene_values = [
            float(request.form['gene1']),
            float(request.form['gene2']),
            float(request.form['gene3']),
            float(request.form['gene4']),
            float(request.form['gene5']),
        ]

        # Scale input features
        scaled_features = scaler.transform([gene_values])

        # Make prediction
        pred = model.predict(scaled_features)[0]

        # Record to CSV log
        with open(LOG_FILE, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(gene_values + [pred])

        # You can customize the meaning of prediction here (e.g. 0 = negative, 1 = positive)
        prediction_label = "Positive" if pred == 1 else "Negative"

        return render_template('result.html', prediction=prediction_label, genes=gene_values)

    except Exception as e:
        return f"Error during prediction: {e}", 400


if __name__ == '__main__':
    app.run(debug=True)
