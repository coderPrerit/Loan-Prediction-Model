from typing import Literal
from typing_extensions import Annotated
from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
import pandas as pd
import pickle


with open("loan_approval.pkl", "rb") as f:
    model = pickle.load(f)

class UserValidation(BaseModel):
    no_of_dependents: Annotated[int, Field(...,)]
    education: Annotated[Literal["Graduate","Not Graduate"], Field(...)]
    self_employed: Annotated[str, Field(...)]
    income_annum: Annotated[int, Field(...)]
    loan_amount: Annotated[int, Field(...)]
    loan_term: Annotated[int, Field(...)]
    cibil_score: Annotated[int, Field(...)]

app = FastAPI()

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="template")

@app.get("/check")
def home():
    return {"message": "This IS Loan Approval Prediction System"}

@app.get("/", response_class=HTMLResponse)
def read_form(request: Request):
    return templates.TemplateResponse(
        "loan.html",
        {
            "request": request,
            "no_of_dependents": "",
            "education": "",
            "self_employed": "",
            "income_annum": "",
            "loan_amount": "",
            "loan_term": "",
            "cibil_score": "",
            "prediction": None
        }
    )

@app.post("/predict_form", response_class=HTMLResponse)
def predict_form(
    request: Request,
    no_of_dependents: int = Form(...),
    education: Literal["Graduate","Not Graduate"] = Form(...),
    self_employed: str = Form(...),
    income_annum: int = Form(...),
    loan_amount: int = Form(...),
    loan_term: int = Form(...),
    cibil_score: int = Form(...)
):
    # Convert self_employed string to boolean
    self_employed_bool = True if self_employed == "True" else False

    data = pd.DataFrame([{
        "no_of_dependents": no_of_dependents,
        "education": education,
        "self_employed": self_employed,
        "income_annum": income_annum,
        "loan_amount": loan_amount,
        "loan_term": loan_term,
        "cibil_score": cibil_score
    }])

    prediction = model.predict(data)[0]

    return templates.TemplateResponse(
        "loan.html",
        {
            "request": request,
            "no_of_dependents": no_of_dependents,
            "education": education,
            "self_employed": self_employed,
            "income_annum": income_annum,
            "loan_amount": loan_amount,
            "loan_term": loan_term,
            "cibil_score": cibil_score,
            "prediction": int(prediction)
        }
    )
