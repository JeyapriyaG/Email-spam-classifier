import joblib

# Load trained model and vectorizer
model = joblib.load("spam_classifier_model.pkl")
cv = joblib.load("vectorizer.pkl")

def predict_message(message):
    """Predict if a given message is spam or ham"""
    data = cv.transform([message])
    prediction = model.predict(data)
    return prediction[0]

if __name__ == "__main__":
    while True:
        msg = input("\nEnter a message (or type 'exit' to quit): ")
        if msg.lower() == "exit":
            break
        result = predict_message(msg)
        print(f"✅ Prediction: {result.upper()}")
