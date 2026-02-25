import streamlit as st
from model.predict import predict_answer

st.title("AI Interview Performance Analyzer")

question = st.text_area("Enter Interview Question")
answer = st.text_area("Enter Your Answer")

if st.button("Analyze"):
    if question.strip() == "" or answer.strip() == "":
        st.warning("Please enter both question and answer.")
    else:
        result = predict_answer(question, answer)
        
        st.subheader("Prediction Result")
        st.success(f"Performance Level: {result}")