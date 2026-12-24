import streamlit as st
import pandas as pd
st.set_page_config(
    page_title="Diabetes Prediction System",
    page_icon="🩺",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background-color: #F7FAFC;
}

h1 {
    color: #174A70;
}

h2, h3 {
    color: #246B91;
}

[data-testid="stSidebar"] {
    background-color: #EAF3F8;
}
</style>
""", unsafe_allow_html=True)

st.title("🩺 Diabetes Prediction System")

st.write("Diabetes is a chronic health condition that affects how the body regulates blood glucose levels. "
"Early identification of diabetes-related risk factors can help individuals become more aware of their health.  \nThis project uses Machine Learning techniques to classify individuals into three categories\n")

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

st.sidebar.title("About This Tool")
st.sidebar.write("  \n This AI-powered tool uses machine learning to assess your diabetes risk based on key health indicators.  \nImportant: This is a screening tool only and should not replace professional medical advice.") 
Form,Insights=st.columns(2)
with Form:
    set1,set2=st.columns(2,gap="large")
    with set1:
        st.subheader("Personal Information")
        Age = st.selectbox("Age Group", range(1, 14))
        Sex=st.radio("Sex",[0,1])
        Education = st.selectbox("Education", range(1, 7))
        Income = st.selectbox("Income", range(1, 9))
        st.write("\n\n")
        st.subheader("Medical history")

        High_Blood_Pressure = st.number_input("Blood pressure",min_value=90, max_value=180, value=120)
        High_cholestrol = st.number_input("Cholestrol level", min_value=40, max_value=100 , value=40)
        Stroke=st.radio("Stroke",[0,1])
        HeartDisease=st.radio("Heart Disease",[0,1])
        Smoker=st.radio("Smoker",[0,1])
        Diffwalk=st.radio("Difficulty in Walking",[0,1])
        
    with set2:
        st.write("\n\n")
        st.subheader("Lifestyle")
        PhysicalAct=st.radio("Physical Activity",[0,1])
        Fruits=st.radio("Fruit Consumption",[0,1])
        Vegetables=st.radio("Vegetables Consumption",[0,1])
        AnyAlcoholConsumption=st.radio("Alcohol Consumption",[0,1])
        st.write("\n\n")
        st.subheader("General Health")
        BMI=st.number_input("BMI",min_value=12,max_value=98,value=45)
        NoDoctor=st.radio("Access To Doctor",[0,1])
        GeneralHealth=st.number_input("General Health",min_value=0,max_value=5,value=1)
        PhysicalHealth=st.number_input("Physical Health",min_value=0,max_value=30,value=1)
        MentalHealth=st.number_input("Mental Health",min_value=1,max_value=30,value=1)
        
        
    submitted=st.button("Predict")
    if submitted:
        pass
    with Insights:
        st.subheader("Health Tips")
        st.write("Prevention Tips:  \n• Maintain healthy weight  \n• Exercise regularly (30 min/day)  \n• Eat balanced diet  \n• Monitor blood sugar  \n• Stay hydrated  \n• Get adequate sleep")
        st.write("\n\n Medical Disclaimer  \nImportant: This tool is for educational purposes only. Always consult with healthcare professionals for medical advice, diagnosis, or treatment.")
