import tensorflow as tf
import numpy as np

MODEL_PATH = "../saved_models/imdb_sentiment"

def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

def predict_sentiment(text: str):
    model = load_model()
    prediction = model.predict([text])
    return "Positive 😀" if prediction[0][0] > 0.5 else "Negative 😡"

if __name__ == "__main__":
    sample = "The movie was amazing, I loved it!"
    print("Input:", sample)
    print("Prediction:", predict_sentiment(sample))
