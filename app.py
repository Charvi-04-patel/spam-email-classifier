import streamlit as st
import joblib
import re

model = joblib.load('model.pkl')
vectorizer = joblib.load('vectorizer.pkl')

st.title("📧 Spam Email Classifier")

text = st.text_area("Enter Email Text")

if st.button("Predict"):

    processed = text.lower()
    processed = re.sub(r'[^a-zA-Z\s]', '', processed)

    tokens = processed.split()

    st.subheader("Processed Text")
    st.write(processed)

    st.subheader("Tokens")
    st.write(tokens)

    vec = vectorizer.transform([processed])
    prediction = model.predict(vec)[0]
    prob = model.predict_proba(vec)[0][1]

    if prediction == 1:
        st.error(f"Spam ❌ (Confidence: {prob:.2f})")
    else:
        st.success(f"Not Spam ✅ (Confidence: {prob:.2f})")