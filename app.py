from flask import Flask, request, jsonify, render_template
import pandas as pd
import joblib

# Load model
model = joblib.load("stroke_model.pkl")

# Prediction function
def predict_stroke(
    gender: str,
    age: float,
    hypertension: int,
    heart_disease: int,
    ever_married: str,
    work_type: str,
    Residence_type: str,
    avg_glucose_level: float,
    bmi: float,
    smoking_status: str
):
    data = {
        "gender": [gender],
        "age": [age],
        "hypertension": [hypertension],
        "heart_disease": [heart_disease],
        "ever_married": [ever_married],
        "work_type": [work_type],
        "Residence_type": [Residence_type],
        "avg_glucose_level": [avg_glucose_level],
        "bmi": [bmi],
        "smoking_status": [smoking_status],
    }

    dataset = pd.DataFrame(data)

    prediction = model.predict(dataset)[0]
    probability = model.predict_proba(dataset)[0].tolist()

    message = (
        "Based on your data, you may have a stroke."
        if prediction == 1
        else "Based on your data, you may not have a stroke."
    )

    return {
        "stroke_prediction": message,
        "probability": {"no_stroke": probability[0], "stroke": probability[1]},
    }

# Initialize Flask app
app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Form data
        data = request.form

        result = predict_stroke(
            data["gender"],
            float(data["age"]),
            int(data["hypertension"]),
            int(data["heart_disease"]),
            data["ever_married"],
            data["work_type"],
            data["Residence_type"],
            float(data["avg_glucose_level"]),
            float(data["bmi"]),
            data["smoking_status"],
        )

        return render_template("index.html", prediction=result["stroke_prediction"], prob=result["probability"])

    except Exception as e:
        return render_template("index.html", error=str(e))

if __name__ == "__main__":
    app.run(debug=True)
