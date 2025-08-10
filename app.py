from flask import Flask, render_template, request
from flask_sqlalchemy import SQLAlchemy
import pickle
import numpy as np

app = Flask(__name__)

# Use PostgreSQL database on Render
app.config['SQLALCHEMY_DATABASE_URI'] = 'postgresql://gana_user:AdjKIo7QdNqL3NhVMArYY2PeY1MYlFv0@dpg-d2cbsr3uibrs738bjqg0-a.oregon-postgres.render.com/gana'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

# Database model
class PredictionLog(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    gene1 = db.Column(db.Float, nullable=False)
    gene2 = db.Column(db.Float, nullable=False)
    gene3 = db.Column(db.Float, nullable=False)
    gene4 = db.Column(db.Float, nullable=False)
    gene5 = db.Column(db.Float, nullable=False)
    prediction = db.Column(db.String(20), nullable=False)

with app.app_context():
    db.create_all()

# Load models
with open('models/logistic regression_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('models/scaler data.pkl', 'rb') as f:
    scaler = pickle.load(f)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        gene_values = [
            float(request.form['gene1']),
            float(request.form['gene2']),
            float(request.form['gene3']),
            float(request.form['gene4']),
            float(request.form['gene5']),
        ]

        scaled_features = scaler.transform([gene_values])
        pred = model.predict(scaled_features)[0]
        prediction_label = "Positive" if pred == 1 else "Negative"

        new_log = PredictionLog(
            gene1=gene_values[0],
            gene2=gene_values[1],
            gene3=gene_values[2],
            gene4=gene_values[3],
            gene5=gene_values[4],
            prediction=prediction_label
        )
        db.session.add(new_log)
        db.session.commit()

        return render_template('result.html', prediction=prediction_label, genes=gene_values)

    except Exception as e:
        return f"Error during prediction: {e}", 400

if __name__ == '__main__':
    app.run(debug=True)
