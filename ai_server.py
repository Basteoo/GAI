from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from tensorflow.keras.models import load_model
import joblib
from pydantic import BaseModel
import pandas as pd

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
model = load_model("fighter_ai.keras")

scaler = joblib.load("scaler.pkl")
encoder = joblib.load("label_encoder.pkl")

print("Ai model loaded!")
@app.get("/")
def home():
    return {"message": "Welcome to the Fighter AI API!"}
    
class Gamestate(BaseModel):
    playerX: float
    playerY: float
    aiX: float
    aiY: float
    distance: float
    playerHealth: float
    aiHealth: float
    playerAttacking: bool
    aiAttacking: bool

@app.post("/predict")
def predict(state: Gamestate):
    data = [[
        state.playerX,
        state.playerY,
        state.aiX,
        state.aiY,
        state.distance,
        state.playerHealth,
        state.aiHealth,
        int(state.playerAttacking),
        int(state.aiAttacking)
    ]]
    data = pd.DataFrame(data, columns=[
        "state__playerX",
        "state__playerY",
        "state__aiX",
        "state__aiY",
        "state__distance",
        "state__playerHealth",
        "state__aiHealth",
        "state__playerAttacking",
        "state__aiAttacking"
    ])

    scaled_data = scaler.transform(data)
    prediction = model.predict(scaled_data, verbose=0)

    predicted_class = prediction.argmax(axis=-1)[0]
    action = encoder.inverse_transform([predicted_class])[0]

    return {"action": action}
    