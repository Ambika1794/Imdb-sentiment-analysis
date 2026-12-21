import streamlit as st
import joblib
import re
from bs4 import BeautifulSoup

# Load the saved model and vectorizer
@st.cache_resource
def load_artifacts():
    model = joblib.load('model.joblib')
    tfidf = joblib.load('tfidf.joblib')
    return model, tfidf

model, tfidf = load_artifacts()

def clean_text(text):
    # BeautifulSoup text extraction
    text = BeautifulSoup(text, 'html.parser').get_text(" ")
    # Lowercase & strip
    text = text.lower().strip()
    # Remove special characters
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    return text

# Streamlit app layout
st.title("🎬 Movie Review Sentiment Analysis")
st.write("Analyze whether a movie review is positive or negative using our trained Logistic Regression model.")

# User input
user_review = st.text_area("Enter your movie review here:", placeholder="Type something...")

if st.button("Predict"):
    if user_review.strip():
        cleaned = clean_text(user_review)
        vectorized = tfidf.transform([cleaned])
        
        # Prediction & probability
        prediction = model.predict(vectorized)[0]
        probabilities = model.predict_proba(vectorized)[0]
        
        neg_prob, pos_prob = probabilities[0], probabilities[1]
        
        if prediction == 1:
            st.success(f"Positive Sentiment (Confidence: {pos_prob:.2%})")
        else:
            st.error(f"Negative Sentiment (Confidence: {neg_prob:.2%})")
            
        # Mini-progress bars
        st.write("**Confidence Scores:**")
        st.write("Positive")
        st.progress(float(pos_prob))
        st.write("Negative")
        st.progress(float(neg_prob))
    else:
        st.warning("Please enter some text before submitting.")
