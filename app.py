import os
from flask import Flask, request, jsonify
from flask_pymongo import PyMongo
from bson import ObjectId
from datetime import datetime
from dotenv import load_dotenv
import numpy as np
import joblib

# Load environment variables
load_dotenv()

app = Flask(__name__)

# Configuration
app.config["MONGO_URI"] = os.getenv("MONGO_URI")
app.config["SECRET_KEY"] = os.getenv("SECRET_KEY", "default_secret_key")

# Initialize MongoDB
mongo = PyMongo(app)

# Load trained Random Forest model
MODEL_PATH = os.path.join("model", "voc_random_forest_model.pkl")
model = joblib.load(MODEL_PATH)
FEATURES = ['mq2_adc', 'mq3_adc', 'mq135_adc', 'temp_c', 'humidity_pct', 'spo2_pct', 'respiratory_rate_bpm']

@app.route('/')
def home():
    return jsonify({"message": "VOC Health Monitoring API is active 🚀"})

# ========== 1️⃣ SENSOR DATA ENDPOINT ==========
@app.route('/api/sensor', methods=['POST'])
def add_sensor_data():
    """Receive sensor data from ESP32, store in DB, and run prediction."""
    try:
        data = request.get_json(force=True)
        if not data:
            return jsonify({"error": "No JSON body provided"}), 400

        # Timestamp
        data['timestamp'] = datetime.utcnow()

        # Prepare data for model
        X = np.array([[data.get(f, 0) for f in FEATURES]])
        pred_label = model.predict(X)[0]
        pred_probs = model.predict_proba(X)[0]
        probabilities = {
            cls: round(float(prob), 3) for cls, prob in zip(model.classes_, pred_probs)
        }

        # Attach prediction to record
        data['prediction'] = pred_label
        data['probabilities'] = probabilities

        # Insert into MongoDB
        result = mongo.db.readings.insert_one(data)

        return jsonify({
            "status": "success",
            "inserted_id": str(result.inserted_id),
            "predicted_disease": pred_label,
            "probabilities": probabilities
        }), 201

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ========== 2️⃣ PREDICTION ENDPOINT ==========
@app.route('/api/predict', methods=['POST'])
def predict_disease():
    """Predict respiratory disease using the trained model."""
    try:
        data = request.get_json(force=True)
        X = np.array([[data[f] for f in FEATURES]])

        # Model prediction
        pred_label = model.predict(X)[0]
        pred_probs = model.predict_proba(X)[0]

        result = {
            "prediction": pred_label,
            "probabilities": {
                cls: round(float(prob), 3) for cls, prob in zip(model.classes_, pred_probs)
            }
        }

        # Optionally log prediction in MongoDB
        mongo.db.predictions.insert_one({
            "input_data": data,
            "prediction": pred_label,
            "probabilities": result["probabilities"],
            "timestamp": datetime.utcnow()
        })

        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 400

# ========== 3️⃣ GET READINGS ENDPOINT ==========
@app.route('/api/readings', methods=['GET'])
def get_readings():
    """Fetch the latest sensor readings from MongoDB."""
    try:
        limit = int(request.args.get("limit", 50))
        cursor = mongo.db.readings.find().sort("timestamp", -1).limit(limit)
        readings = []
        for doc in cursor:
            doc["_id"] = str(doc["_id"])
            readings.append(doc)
        return jsonify(readings)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# Run Flask app
if __name__ == '__main__':
    port = int(os.getenv("PORT", 5000))
    app.run(host='0.0.0.0', port=port, debug=True)
