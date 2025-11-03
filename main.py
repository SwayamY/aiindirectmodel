import os
import json
import requests
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import google.generativeai as genai
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure Gemini API key
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

# FastAPI app
app = FastAPI(title="Smart Fill API (Gemini Version)")

# Allow all origins for simplicity (can restrict later)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ML model endpoint
ML_ENDPOINT = "https://mlmodel-6b10.onrender.com/predict"

# Prompt template for Gemini
PROMPT_TEMPLATE = """
You are given a location input from the user. 
Based on it, fill out all the required numerical and categorical parameters
for the following ML prediction input JSON.

Ensure the JSON matches this schema exactly:
{
"Temperature":float,"Humidity":float,"Rainfall":float,"Soil_Type":int,"pH":float,"EC":float,
"OC":float,"N":int,"P":int,"K":int,"Ca":float,"Mg":float,"S":float,"Zn":float,"Fe":float,
"Cu":float,"Mn":float,"B":float,"Mo":float,"CEC":int,"Sand":int,"Silt":int,"Clay":int,
"Bulk_Density":float,"Water_Holding_Capacity":int,"Slope":float,"Aspect":int,"Elevation":int,
"Solar_Radiation":int,"Wind_Speed":int,"NDVI":float,"EVI":float,"LAI":float,"Chlorophyll":int,
"GDD":int,"Crop_Type":int,"Planting_Date":int,"Harvest_Date":int,"Growth_Stage":int,
"Irrigation_Frequency":int,"Fertilizer_Type":int,"Pesticide_Usage":int,"Region":int,
"Season":int,"Year":int
}

Example valid JSON:
{
"Temperature":31.5,"Humidity":75,"Rainfall":420,"Soil_Type":2,"pH":6.2,"EC":0.4,"OC":0.9,"N":70,"P":25,"K":120,
"Ca":4.8,"Mg":3.0,"S":1.6,"Zn":0.8,"Fe":2.1,"Cu":0.6,"Mn":1.2,"B":0.5,"Mo":0.2,"CEC":17,"Sand":38,"Silt":32,
"Clay":30,"Bulk_Density":1.3,"Water_Holding_Capacity":46,"Slope":2.5,"Aspect":90,"Elevation":210,
"Solar_Radiation":18,"Wind_Speed":11,"NDVI":0.62,"EVI":0.47,"LAI":3.1,"Chlorophyll":33,"GDD":1520,
"Crop_Type":2,"Planting_Date":20240610,"Harvest_Date":20241115,"Growth_Stage":2,
"Irrigation_Frequency":2,"Fertilizer_Type":3,"Pesticide_Usage":2,"Region":3,"Season":1,"Year":2025
}

Only return the JSON.
"""

@app.post("/smartfill")
async def smart_fill(location: dict):
    """
    Takes a location input and auto-fills ML model input using Gemini.
    Sends it to the /predict endpoint and returns the model prediction.
    """
    user_location = location.get("location", "")
    if not user_location:
        raise HTTPException(status_code=400, detail="Missing 'location' in request body")

    try:
        model = genai.GenerativeModel("gemini-2.5-flash")


        response = model.generate_content([
            PROMPT_TEMPLATE,
            f"Location: {user_location}"
        ])

        filled_json_str = response.text.strip()

        # Try to extract JSON only
        start = filled_json_str.find("{")
        end = filled_json_str.rfind("}") + 1
        filled_json_str = filled_json_str[start:end]

        try:
            filled_json = json.loads(filled_json_str)
        except json.JSONDecodeError:
            raise HTTPException(status_code=500, detail="Gemini returned invalid JSON format")

        # Send to ML endpoint
        ml_response = requests.post(ML_ENDPOINT, json=filled_json)
        if ml_response.status_code != 200:
            raise HTTPException(status_code=ml_response.status_code, detail=ml_response.text)

        prediction = ml_response.json()
        return {"input_used": filled_json, "prediction": prediction}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/")
def root():
    return {"message": "SmartFill API (Gemini version) is running!"}
