from flask import Flask, request, jsonify
import joblib

app = Flask(__name__)

# Load the trained AI model
model = joblib.load("theft_detection_model.pkl")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json  # get data from request

    motion = data["motion_intensity"]
    unlock = data["unlock_attempts"]
    sim = data["sim_change"]
    location = data["location_jump"]
    usage = data["unusual_usage"]

    # AI prediction
    prediction = model.predict([[motion, unlock, sim, location, usage]])

    return jsonify({"prediction": int(prediction[0])})

if __name__ == "__main__":
    app.run(debug=True)