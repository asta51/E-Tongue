from flask import Flask, request, jsonify
from flask_sqlalchemy import SQLAlchemy
import torch
import torch.nn as nn
import joblib
import numpy as np
import pandas as pd
from db_setup import SensorReading, db, DATABASE_URI

# --- Re-define the Model Class ---
class TasteClassifier(nn.Module):
    def __init__(self):
        super(TasteClassifier, self).__init__()
        self.layer1 = nn.Linear(6, 128)
        self.layer2 = nn.Linear(128, 64)
        self.layer3 = nn.Linear(64, 5)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.layer1(x))
        x = self.relu(self.layer2(x))
        x = self.layer3(x)
        return x

# --- Initialization ---
app = Flask(__name__)
app.config['SQLALCHEMY_DATABASE_URI'] = DATABASE_URI
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db.init_app(app)

# --- Load Model and Artifacts ---
MODEL_PATH = '../models/nn_model.pth'
SCALER_PATH = '../models/scaler.joblib'
ENCODER_PATH = '../models/label_encoder.joblib'
model = TasteClassifier()
model.load_state_dict(torch.load(MODEL_PATH))
model.eval()
scaler = joblib.load(SCALER_PATH)
encoder = joblib.load(ENCODER_PATH)

print("✅ Model, scaler, and encoder loaded successfully.")

# --- API Endpoints ---
@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    try:
        features = np.array([[
            data['avg_tds'], data['peak_tds'], data['std_tds'],
            data['avg_mq135'], data['peak_mq135'], data['std_mq135']
        ]])
        features_scaled = scaler.transform(features)
        features_tensor = torch.FloatTensor(features_scaled)
        
        with torch.no_grad():
            outputs = model(features_tensor)
            probabilities_tensor = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted_idx = torch.max(probabilities_tensor, 1)
            
        predicted_label = encoder.inverse_transform([predicted_idx.item()])[0]
        confidence_score = confidence.item()
        # --- NEW: Prepare probabilities dictionary for DB and response ---
        probabilities_dict = dict(zip(encoder.classes_, probabilities_tensor.numpy().flatten().tolist()))

        new_reading = SensorReading(
            avg_tds=data['avg_tds'], peak_tds=data['peak_tds'], std_tds=data['std_tds'],
            avg_mq135=data['avg_mq135'], peak_mq135=data['peak_mq135'], std_mq135=data['std_mq135'],
            predicted_label=predicted_label,
            confidence=confidence_score,
            probabilities=probabilities_dict # <-- ADDED THIS
        )
        db.session.add(new_reading)
        db.session.commit()
        
        response = {
            'prediction': predicted_label,
            'confidence': confidence_score,
            'probabilities': probabilities_dict
        }
        return jsonify(response)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/sensor-data', methods=['GET'])
def get_sensor_data():
    readings = SensorReading.query.order_by(SensorReading.timestamp.desc()).all()
    data = [{
        'timestamp': r.timestamp.isoformat(),
        'avg_tds': r.avg_tds, 'peak_tds': r.peak_tds, 'std_tds': r.std_tds,
        'avg_mq135': r.avg_mq135, 'peak_mq135': r.peak_mq135, 'std_mq135': r.std_mq135,
        'prediction': r.predicted_label,
        'confidence': r.confidence,
        'probabilities': r.probabilities # <-- ADDED THIS
    } for r in readings]
    return jsonify(data)

@app.route('/classification', methods=['GET'])
def get_latest_classification():
    latest = SensorReading.query.order_by(SensorReading.timestamp.desc()).first()
    if latest:
        return jsonify({'latest_prediction': latest.predicted_label})
    return jsonify({'latest_prediction': 'N/A'})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
