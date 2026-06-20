import os
import joblib
import pandas as pd
from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles

app = FastAPI()

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

model_path = "model_pipeline.pkl"
if os.path.exists(model_path):
    pipeline = joblib.load(model_path)
else:
    pipeline = None
    print("Warning: model_pipeline.pkl not found! Predictions will not work.")

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """Renders the main HTML form."""
    return templates.TemplateResponse(
        request=request, 
        name="index.html", 
        context={"prediction": None}
    )

@app.post("/predict", response_class=HTMLResponse)
async def predict(
    request: Request,
    hours_studied: float = Form(...),
    previous_scores: float = Form(...),
    extracurriculars: str = Form(...),
    sleep_hours: float = Form(...),
    sample_papers: float = Form(...)
):
    """Handles form submission, makes a prediction, and returns the result."""
    if not pipeline:
        return templates.TemplateResponse(
            request=request, 
            name="index.html", 
            context={"prediction": "Error: Model file not found. Please train the model first."}
        )
    
    extracurriculars_val = 1 if extracurriculars.lower() == 'yes' else 0
    
    input_df = pd.DataFrame([[
        hours_studied, 
        previous_scores, 
        extracurriculars_val, 
        sleep_hours, 
        sample_papers
    ]], columns=[
        'Hours Studied', 
        'Previous Scores', 
        'Extracurricular Activities', 
        'Sleep Hours', 
        'Sample Question Papers Practiced'
    ])
    
    pred = pipeline.predict(input_df)[0]
    
    if hasattr(pred, '__iter__'):
        pred = pred[0]
        
    result_text = f"Predicted Performance Index: {pred:.2f}"
    
    return templates.TemplateResponse(
        request=request, 
        name="index.html", 
        context={"prediction": result_text}
    )