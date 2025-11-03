from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import joblib
import numpy as np
import pandas as pd
import os

# --- FastAPI Setup ---
app = FastAPI()

# Create template directory path
templates = Jinja2Templates(directory="templates")

# --- Load model and label encoders ---
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.pkl")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("⚠️ model.pkl not found. Please run your notebook first to train and save it.")

model = joblib.load(MODEL_PATH)

# --- Define categorical options for dropdowns ---
categorical_values = {
    "Manufacturer": ["BMW", "Mercedes-Benz", "Toyota", "Audi", "Nissan", "Kia", "Hyundai", "Ford", "Chevrolet"],
    "Category": ["Sedan", "Hatchback", "SUV", "Coupe", "Crossover", "Convertible", "Minivan"],
    "Leather interior": ["Yes", "No"],
    "Fuel type": ["Petrol", "Diesel", "Hybrid", "Electric"],
    "Gear box type": ["Automatic", "Manual", "Tiptronic", "Variator"]
}


# --- Homepage ---
@app.get("/", response_class=HTMLResponse)
async def read_form(request: Request):
    return templates.TemplateResponse(
        "index.html",
        {"request": request, "categorical_values": categorical_values}
    )


# --- Prediction route ---
@app.post("/predict", response_class=HTMLResponse)
async def predict(
    request: Request,
    levy: float = Form(...),
    manufacturer: str = Form(...),
    prod_year: int = Form(...),
    category: str = Form(...),
    leather_interior: str = Form(...),
    fuel_type: str = Form(...),
    engine_volume: float = Form(...),
    mileage: float = Form(...),
    cylinders: int = Form(...),
    gear_box_type: str = Form(...),
    airbags: int = Form(...)
):
    try:
        # --- Prepare input as DataFrame (match training features) ---
        input_dict = {
            "Levy": [levy],
            "Manufacturer": [manufacturer],
            "Prod. year": [prod_year],
            "Category": [category],
            "Leather interior": [leather_interior],
            "Fuel type": [fuel_type],
            "Engine volume": [engine_volume],
            "Mileage": [mileage],
            "Cylinders": [cylinders],
            "Gear box type": [gear_box_type],
            "Airbags": [airbags]
        }

        input_df = pd.DataFrame(input_dict)

        # --- Predict ---
        prediction = model.predict(input_df)[0]

        # --- Show result ---
        return templates.TemplateResponse(
            "result.html",
            {"request": request, "prediction": float(prediction), "input_data": input_dict}
        )

    except Exception as e:
        return templates.TemplateResponse(
            "index.html",
            {
                "request": request,
                "error": f"An error occurred during prediction: {e}",
                "categorical_values": categorical_values
            }
        )
