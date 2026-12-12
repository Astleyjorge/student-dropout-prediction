from fastapi import FastAPI 
from pydantic import BaseModel
import joblib
import pandas as pd 

app = FastAPI()

model = joblib.load("dropout_model.pkl")

class Student(BaseModel):
    age_at_enrollment: int 
    admission_grade: float 
    scholarship_holder: int 
    debtor: int 
    tuition_fees_up_to_date: int 
    units_enrolled: int 
    units_approved: int 
    first_sem_grade: float

@app.post("/predict-dropout")
def predict_dropout(student: Student):
    data = pd.DataFrame([{
        "Age at enrollment": student.age_at_enrollment,
        "Admission grade": student.admission_grade,
        "Scholarship holder": student.scholarship_holder,
        "Debtor": student.debtor,
        "Tuition fees up to date": student.tuition_fees_up_to_date,
        "Curricular units 1st sem (enrolled)": student.units_enrolled,
        "Curricular units 1st sem (approved)": student.units_approved,
        "Curricular units 1st sem (grade)": student.first_sem_grade,
    }])

    probability = model.predict_proba(data) [0] [1]

    if probability >= 0.70:
        risk = "High"
        action = "Priority advisor meeting"
    elif probability >= 0.40:
        risk = "Medium"
        action = "Check academic progress and fees"
    else:
        risk = "Low"
        action = "Normal support"
    
    return {
        "dropout_probability": round(float(probability), 2), 
        "risk": risk, 
        "action": action,
    }

