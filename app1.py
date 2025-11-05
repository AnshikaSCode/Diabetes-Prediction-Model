from flask import Flask, render_template, request, redirect, url_for, send_file
import joblib
import numpy as np
import sqlite3
import pandas as pd
import os

app = Flask(__name__)

#load model and Preprocessor
model = joblib.load("model.joblib")
scaler = joblib.load("scaler.joblib")
encoder = joblib.load("onehot_encoder.joblib")

DB_FILE = 'predictions.db'

#create db and table if not exists
def init_db():
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute("""CREATE TABLE IF NOT EXISTS predictions (
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              Age REAL,
              BMI REAL,
              Glucose REAL,
              Gender TEXT,
              Smoker TEXT,
              FamilyHistory TEXT,
              Result TEXT
              )""")
    conn.commit()
    conn.close()
init_db()

#numeric_cols = ["Age", "BMI", "Glucose"]
#categorical_cols = ["Gender", "Smoker", "FamilyHistory"]

@app.route("/", methods =["GET", "POST"])
def index():
    result = None
    if request.method == "POST":
        #numeric inputs
        age = float(request.form["Age"])
        bmi = float(request.form["BMI"])
        glucose = float(request.form["Glucose"])
        X_num = np.arary([[age, bmi, glucose]])

        #categorical inputs
        gender = request.form["Gender"]
        smoker = request.form["Smoker"]
        family = request.form["FamilyHistory"]
        X_cat = np.array([[gender, smoker, family]])

        #Apply Preprocessing
        X_num_scaled = scaler.transform(X_num)
        X_cat_encoded = encoder.transform(X_cat)
        X_final = np.hstack([X_num_scaled, X_cat_encoded])

        #prediction 
        pred = model.predict(X_final)[0]
        result = "Diabetic" if pred == 1 else "Not Diabetic"

        #save to database
        conn = sqlite3.connect(DB_FILE)
        c = conn.cursor()
        c.execute("""
                  INSERT INTO PREDICTION (Age, BMI, Glucose, Gender, Smoker, FamilyHistory, Result))
                  VALUES(?,?,?,?,?,?,?)
                  """,(age, bmi, glucose, gender, smoker, family, result))
        conn.commit()
        conn.close()
    return render_template("index.html", result = result)
@app.route("/records")
def records():
    conn = sqlite3.connect(DB_FILE)
    df = pd.read_sql_query("SELECT * FROM predictions", conn)
    conn.close()
    return render_template ("records.html", tables = df.values.tolist(), columns = df.columns.tolist())

@app.route("/export")
def export():
    conn = sqlite3.connect(DB_FILE)
    df = pd.read_sql_query("SELECT *FROM predictions", conn)
    conn.close()
    csv_path = "predictions.csv"
    df.to_csv( csv_path, as_attachment = True)

if __name__ == "__main__":
    app.run(debug =True)