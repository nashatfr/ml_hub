from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

# Load model and preprocessing objects (FOR LOGISTIC REGRESSIONn)
model = joblib.load("Models/LR_model.pkl")
scaler = joblib.load("Models/LR_scaler.pkl")
encoders = joblib.load("Models/LR_encoders.pkl")
feature_order = joblib.load("Models/feature_order.pkl")
# Load Salary Prediction model and scaler ( for simple linear regression)
salary_model = joblib.load("Models/SimpleLR_SalaryModel.pkl")
salary_scaler = joblib.load("Models/SimpleLR_Scaler.pkl")
# Load KNN Income Prediction model and preprocessing objects
knn_model = joblib.load("Models/knn_model.joblib")
knn_scaler = joblib.load("Models/KNN_scaler.joblib")
knn_categorical_cols = joblib.load("Models/KNN_categorical_cols.joblib")
knn_feature_order = joblib.load("Models/KNN_model_columns.joblib")
#loading the exam score GD model and the scaler
gd_model = joblib.load("Models/GD_exam_score_model.pkl")
gd_scaler = joblib.load("Models/GD_scaler.pkl")
# loading the exam score KNN model and the preprocessing objects
KNN_exam_model = joblib.load("Models/KNN_model.joblib")
kNN_exam_scaler = joblib.load("Models/KNN_scaler.joblib")
le_dict = joblib.load("Models/KNN_ordinal_encoders.joblib")
ohe = joblib.load("Models/KNN_ohe_encoder.joblib")
training_cols = joblib.load("Models/KNN_training_columns.joblib")



numeric_features = ["Age", "RestingBP", "Cholesterol", "FastingBS", "MaxHR", "Oldpeak"]
categorical_features = ["Sex", "ChestPainType", "ExerciseAngina", "RestingECG", "ST_Slope"]

@app.route('/')
def home():
    return render_template('HomePage.html')

@app.route('/heart')
def heart():
    return render_template('heart.html')

@app.route('/predict_heart', methods=['POST'])
def predict_heart():
    data = {col: request.form[col] for col in numeric_features + categorical_features}

    for col in numeric_features:
        data[col] = float(data[col])

    for col in categorical_features:
        data[col] = encoders[col].transform([data[col]])[0]

    df = pd.DataFrame([data])

   
    df[numeric_features] = scaler.transform(df[numeric_features])
    
    df = df[feature_order]
    
    prediction = model.predict(df)[0]
    prediction_proba = model.predict_proba(df)[0][1]  

    return render_template('heart.html', prediction=int(prediction), probability=round(prediction_proba*100,2))

@app.route("/salary")
def salary():
    return render_template('salary.html')

@app.route("/predict_salary", methods=['POST'])
def predict_salary():
    experience = float(request.form['Experience'])
    
    df = pd.DataFrame([[experience]], columns=['Experience'])
    df_scaled = salary_scaler.transform(df)
    
    prediction = salary_model.predict(df_scaled)[0]
    
    return render_template('salary.html', prediction=round(prediction, 2))

@app.route('/income')
def income():
    return render_template('income.html')

@app.route('/predict_income', methods=['POST'])
def predict_income():


    age = int(request.form['age'])
    fnlwgt = int(request.form['fnlwgt'])
    education_str = request.form['education']  
    capital_gain = int(request.form['capital.gain'])
    capital_loss = int(request.form['capital.loss'])
    hours_per_week = int(request.form['hours.per.week'])
  
    education_map = {
        "Preschool": 1,
        "1st-4th": 2,
        "5th-6th": 3,
        "7th-8th": 4,
        "9th": 5,
        "10th": 6,
        "11th": 7,
        "12th": 8,
        "HS-grad": 9,
        "Some-college": 10,
        "Assoc-voc": 11,
        "Assoc-acdm": 12,
        "Bachelors": 13,
        "Masters": 14,
        "Doctorate": 15,
        "Prof-school": 16
    }

    education_num = education_map[education_str]   #converted

    input_data = {
        "age": age,
        "fnlwgt": fnlwgt,
        "education": education_str,
        "education.num": education_num,
        "capital.gain": capital_gain,
        "capital.loss": capital_loss,
        "hours.per.week": hours_per_week,
        # ... include all other features
    }

    df = pd.DataFrame([input_data])

 
    scaler = joblib.load("Models/KNN_scaler.joblib")
    model = joblib.load("Models/knn_model.joblib") # this is missing asjqwoiehfosi idc
    model_columns = joblib.load("Models/KNN_model_columns.joblib")

    
    df = pd.get_dummies(df)
    df = df.reindex(columns=model_columns, fill_value=0)

    numeric_cols = ["age", "fnlwgt", "education.num", "capital.gain", "capital.loss", "hours.per.week"]
    df[numeric_cols] = scaler.transform(df[numeric_cols])

    prediction = model.predict(df)[0]
    income_label = "<= 50K annually" if prediction == 0 else "> 50K annually"

    return render_template("income.html", prediction=prediction,  income_label=income_label)

@app.route("/exam")
def exam():
    return render_template("exam.html")

@app.route("/predict_exam", methods=["POST"])
def predict_exam():
    data = request.get_json()

    study_hours = float(data["study_hours"])
    class_attendance = float(data["class_attendance"])
    sleep_hours = float(data["sleep_hours"])

    df = pd.DataFrame(
        [[study_hours, class_attendance, sleep_hours]],
        columns=["study_hours", "class_attendance", "sleep_hours"]
    )

    df_scaled = gd_scaler.transform(df)
    prediction = gd_model.predict(df_scaled)[0]

    return jsonify({
        "prediction": round(float(prediction), 2)
    })

@app.route('/knn_exam')
def knn_exam():
    return render_template('KNN_exam_score.html')


@app.route("/predict_knn_exam", methods=["POST"])
def predict_knn_exam():
    data = request.get_json()

    # Extract inputs
    study_hours = float(data["study_hours"])
    class_attendance = float(data["class_attendance"])
    sleep_hours = float(data["sleep_hours"])
    sleep_quality = data["sleep_quality"].lower()
    facility_rating = data["facility_rating"].lower()
    study_method = data["study_method"].lower()

    # Build DataFrame from user input
    df = pd.DataFrame([[study_hours, class_attendance, sleep_hours,
                        sleep_quality, study_method, facility_rating]],
                      columns=["study_hours", "class_attendance", "sleep_hours",
                               "sleep_quality", "study_method", "facility_rating"])

    # Encode ordinal features
    for col in ["sleep_quality", "facility_rating"]:
        df[col] = le_dict[col].transform(df[col])

    # One-hot encode nominal feature
    ohe_array = ohe.transform(df[["study_method"]])
    ohe_cols = ohe.get_feature_names_out(["study_method"])
    ohe_df = pd.DataFrame(ohe_array, columns=ohe_cols, index=df.index)
    df = df.drop(columns=["study_method"])
    df = pd.concat([df, ohe_df], axis=1)

    # Reindex to training columns **excluding the target column**
    feature_cols = [c for c in training_cols if c != "exam_score"]
    df = df.reindex(columns=feature_cols, fill_value=0)

    # Scale all features
    df_scaled = kNN_exam_scaler.transform(df)

    # Predict
    prediction = KNN_exam_model.predict(df_scaled)[0]

    return jsonify({"prediction": round(float(prediction), 2)})

 
if __name__ == '__main__':
    app.run(debug=True)