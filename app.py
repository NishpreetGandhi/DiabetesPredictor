import streamlit as st
import pandas as pd

st.title("Diabetes Prediction System")
st.write("Diabetes is a chronic health condition that affects how the body regulates blood glucose levels. "
"Early identification of diabetes-related risk factors can help individuals become more aware of their health.")

st.write("This project uses Machine Learning techniques to classify individuals into three categories\n")

No_Diabetes,Prediabetes,Diabetes=st.columns(3)
with No_Diabetes:
    st.subheader("No Diabetes")
    st.write("Individuals who do not have diabetes or prediabetes.")
with Prediabetes:
    st.subheader("Prediabetes")
    st.write("A condition in which blood glucose levels are higher than normal but not high enough to be classified as diabetes.")
with Diabetes:
    st.subheader("Diabetes")
    st.write("A chronic condition in which blood glucose levels are consistently too high due to problems with insulin production or function.")

with st.form("Diabetes Form"):
    High_Blood_Pressure = st.number_input("Blood pressure",min_value=90, max_value=180, value=120)
    High_cholestrol = st.number_input("Cholestrol level", min_value=40, max_value=100 , value=40)
    submitted=st.form_submit_button("Predict")
    if submitted:
        st.write("Result: ")
