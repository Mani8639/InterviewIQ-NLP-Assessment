import pickle
from utils.preprocess import preprocess

model = pickle.load(open("saved_model/model.pkl", "rb"))
vectorizer = pickle.load(open("saved_model/vectorizer.pkl", "rb"))

def predict_answer(question, answer):
    combined = question + " " + answer
    clean = preprocess(combined)
    vec = vectorizer.transform([clean])
    prediction = model.predict(vec)
    return prediction[0]