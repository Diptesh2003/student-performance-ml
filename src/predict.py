import joblib
import pandas as pd


def load_model():
    return joblib.load("models/model.pkl")


def predict(input_data):
    model = load_model()
    df = pd.DataFrame([input_data])
    prediction = model.predict(df)
    return prediction[0]


if __name__ == "__main__":
    sample = {
        "gender": "female",
        "race/ethnicity": "group B",
        "parental level of education": "bachelor's degree",
        "lunch": "standard",
        "test preparation course": "none",
        "math score": 72,
        "reading score": 85,
        "writing score": 80
    }

    result = predict(sample)
    print("Predicted Performance:", result)