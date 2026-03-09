import pickle
with open("abalone_model.pkl", "wb") as f:
pickle.dump(model, f)
from flask import Flask, request, jsonify, render_template
import numpy as np
import pickle

# Initialize app
app = Flask(__name__)

# Load trained model
with open("abalone_model.pkl", "rb") as f:
    model = pickle.load(f)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json()

    # Expected input features
    length = data["Length"]
    diameter = data["Diameter"]
    height = data["Height"]
    whole_weight = data["Whole_weight"]
    shucked_weight = data["Shucked_weight"]
    viscera_weight = data["Viscera_weight"]
    shell_weight = data["Shell_weight"]

    features = np.array([[length, diameter, height,
                          whole_weight, shucked_weight,
                          viscera_weight, shell_weight]])

    prediction = model.predict(features)

    return jsonify({
        "predicted_rings": float(prediction[0])
    })

if __name__ == "__main__":
    app.run(debug=True)