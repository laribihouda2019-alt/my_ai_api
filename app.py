# ==============================
# جاهز للاستخدام: Flask API + AI كامل
# ==============================
!pip install flask-ngrok joblib pandas -q

from flask import Flask, request, jsonify
from flask_ngrok import run_with_ngrok
import joblib
import pandas as pd
import datetime

# ------------------------------
# إنشاء التطبيق
# ------------------------------
app = Flask(__name__)
run_with_ngrok(app) # يعطي رابط ngrok تلقائي

# ------------------------------
# تحميل النموذج والـ vectorizer
# ------------------------------
model = joblib.load("doctor_recommendation_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

# ------------------------------
# Doctor Recommendation
# ------------------------------
@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    symptoms = data.get("symptoms", "")
    vectorized = vectorizer.transform([symptoms])
    prediction = model.predict(vectorized)[0]
    return jsonify({"specialty": prediction})

# ------------------------------
# Admin Helper
# ------------------------------
@app.route("/admin/check_documents", methods=["POST"])
def check_documents():
    entries = request.json.get("entries", [])
    results = []
    for entry in entries:
        if len(entry.get("documents", [])) >= 2:
            status = "APPROVE"
        else:
            status = "REJECT"
        results.append({"name": entry["name"], "type": entry["type"], "status": status})
    return jsonify(results)

# ------------------------------
# Patient Medication Reminders
# ------------------------------
@app.route("/medication/reminders", methods=["POST"])
def medication_reminders():
    reminders = request.json.get("reminders", [])
    notifications = []
    now = datetime.datetime.now()
    for r in reminders:
        notifications.append(f"⏰ Reminder for {r['patient']} to take {r['medicine']} at {r['time']}")
    return jsonify({"notifications": notifications})

# ------------------------------
# Frequent Disease Alerts
# ------------------------------
@app.route("/admin/frequent_diseases", methods=["POST"])
def frequent_diseases():
    diagnoses = request.json.get("diagnoses", [])
    df = pd.DataFrame(diagnoses, columns=["disease", "doctor"])
    threshold = 3 # عدد مرات التكرار لإرسال تنبيه
    counts = df["disease"].value_counts()
    alerts = counts[counts >= threshold]
    if not alerts.empty:
        alerts_dict = alerts.to_dict()
        return jsonify({"alerts": alerts_dict})
    else:
        return jsonify({"alerts": {}})

# ------------------------------
# تشغيل التطبيق
# ------------------------------
app.run()