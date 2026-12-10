import streamlit as st
import pandas as pd
import joblib

MODEL_PATH = "models/modelo_diabetes.joblib"
model = joblib.load(MODEL_PATH)
scaler = joblib.load("models/scaler_diabetes.joblib")

st.set_page_config(page_title="Predicción de Diabetes", page_icon="🩺", layout="centered")


st.markdown("""
<style>
h1 { color: #0F766E; border-bottom: 3px solid #14B8A6; padding-bottom: 0.3rem; }
[data-testid="stSidebar"] { background-color: #E6F4F1; }
div.stButton > button { background-color: #0F766E; color: white; border-radius: 8px; border: none; }
div.stButton > button:hover { background-color: #14B8A6; color: white; }
</style>
""", unsafe_allow_html=True)
st.title("🩺 Predicción de Diabetes")
st.write("""
Esta aplicación presenta un modelo predictivo desarrollado a partir del conjunto de datos Pima Indians Diabetes Database, el cual recopila información clínica de mujeres de origen pima en estado de embarazo.

El propósito del modelo es predecir la probabilidad de desarrollar diabetes tipo 2 a partir de variables fisiológicas como los niveles de glucosa, presión arterial, índice de masa corporal, grosor de piel, nivel de insulina y antecedentes familiares de diabetes.

El dataset fue recopilado por el National Institute of Diabetes and Digestive and Kidney Diseases (NIDDK) y contiene registros reales de pacientes. Todas las participantes son mujeres mayores de 21 años y en condición de embarazo, lo que permite estudiar cómo distintos indicadores clínicos pueden relacionarse con la aparición de diabetes gestacional.
""")

st.sidebar.header("Ingrese los valores del paciente")

pregnancies = st.sidebar.number_input("Número de embarazos", min_value=0, max_value=20, value=1)
glucose = st.sidebar.number_input("Nivel de glucosa (mg/dL)", min_value=0, max_value=250, value=120)
blood_pressure = st.sidebar.number_input("Presión arterial (mm Hg)", min_value=0, max_value=150, value=70)
bmi = st.sidebar.number_input("Índice de masa corporal (BMI)", min_value=0.0, max_value=70.0, value=25.0, step=0.1)
dpf = st.sidebar.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.5, step=0.01)
age = st.sidebar.number_input("Edad", min_value=1, max_value=120, value=33)


input_data = pd.DataFrame({
    'Pregnancies': [pregnancies],
    'Glucose': [glucose],
    'BloodPressure': [blood_pressure],
    'BMI': [bmi],
    'DiabetesPedigreeFunction': [dpf],
    'Age': [age]
})

# Escalar los datos ingresados
input_scaled = scaler.transform(input_data)

if st.button("Predecir"):
    print(input_data)
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]

    print(prediction)
    print(probability)

    st.subheader("📊 Resultado de la predicción:")
    if prediction == 1:
        st.error(f"**Resultado: Positivo para Diabetes (Riesgo Alto)**")
    else:
        st.success(f"**Resultado: Negativo para Diabetes (Riesgo Bajo)**")

    st.metric(label="Probabilidad estimada de diabetes", value=f"{probability*100:.2f}%")

    st.write("📋 Datos ingresados:")
    st.dataframe(input_data)


st.markdown("""
---
**Notas:**
- El modelo fue entrenado con datos clínicos reales del dataset de *Pima Indians Diabetes Database*.
- Las predicciones no sustituyen el diagnóstico médico profesional.
""")