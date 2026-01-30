import pickle
import pandas as pd

MODEL_PATH = "models/random_forest.pkl"

def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)

model = load_model()

def predict_price(input_data: dict):
    """
    input_data example:
    {
        "area": 1200,
        "bedrooms": 3,
        "bathrooms": 2,
        "age": 5,
        "location": "CityCenter",
        "property_type": "Apartment"
    }
    """
    df = pd.DataFrame([input_data])
    prediction = model.predict(df)[0]
    return prediction
