import streamlit as st
import pickle

# Load saved model and vectorizer
model = pickle.load(open("sentiment_model.pkl", "rb"))
vectorizer = pickle.load(open("tfidf_vectorizer.pkl", "rb"))

# Page title
st.title("Sentiment Analysis App")
st.write("Enter a sentence to check sentiment")

# Input box
user_input = st.text_input("Enter your text")

# Prediction button
if st.button("Predict"):

    if user_input.strip() != "":

        text_vector = vectorizer.transform([user_input])

        prediction = model.predict(text_vector)[0]

        if prediction == 0:
            st.error("Negative Sentiment")

        elif prediction == 1:
            st.info("Neutral Sentiment")

        elif prediction == 2:
            st.success("Positive Sentiment")