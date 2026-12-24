import streamlit as st
import pandas as pd
import joblib

model = joblib.load("model_wine.pkl")
fitur = joblib.load("fitur_wine.pkl")

st.title("Prediksi Kualitas White Wine")
st.write("Masukkan hasil uji fisikokimia wine untuk memprediksi apakah kualitasnya bagus.")

default = {
    "fixed acidity": 6.8, "volatile acidity": 0.26, "citric acid": 0.32,
    "residual sugar": 5.2, "chlorides": 0.04, "free sulfur dioxide": 30.0,
    "total sulfur dioxide": 120.0, "density": 0.994, "pH": 3.18,
    "sulphates": 0.47, "alcohol": 10.4,
}

col1, col2 = st.columns(2)
input_user = {}
for i, f in enumerate(fitur):
    kolom = col1 if i % 2 == 0 else col2
    input_user[f] = kolom.number_input(f, value=float(default.get(f, 0.0)), format="%.4f")

if st.button("Prediksi"):
    df_input = pd.DataFrame([input_user])[fitur]
    pred = model.predict(df_input)[0]
    proba = model.predict_proba(df_input)[0][1]
    if pred == 1:
        st.success(f"Prediksi: kualitas BAGUS (probabilitas {proba:.1%})")
    else:
        st.warning(f"Prediksi: kualitas BIASA (probabilitas bagus {proba:.1%})")