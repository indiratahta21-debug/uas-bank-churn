import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Churn Nasabah", layout="wide")

df = pd.read_csv("BankChurners.csv")
drop_cols = [
    "CLIENTNUM",
    "Naive_Bayes_Classifier_Attrition_Flag_Card_Category_Contacts_Count_12_mon_Dependent_count_Education_Level_Months_Inactive_12_mon_1",
    "Naive_Bayes_Classifier_Attrition_Flag_Card_Category_Contacts_Count_12_mon_Dependent_count_Education_Level_Months_Inactive_12_mon_2",
]
model = joblib.load("best_churn_model.joblib")

st.title("Prediksi Churn Nasabah Bank")
menu = st.sidebar.radio("Menu", ["EDA", "Prediksi"])

if menu == "EDA":
    st.bar_chart(df["Attrition_Flag"].value_counts())
    st.dataframe(df.drop(columns=["Attrition_Flag"] + drop_cols).head(20))
else:
    idx = st.number_input("Baris data", 0, len(df) - 1, 0)
    row = df.drop(columns=["Attrition_Flag"] + drop_cols).iloc[[int(idx)]]
    st.dataframe(row)
    if st.button("Prediksi"):
        hasil = model.predict(row)[0]
        prob = model.predict_proba(row)[0][1]
        st.write("Attrited Customer" if hasil == 1 else "Existing Customer", f"({prob:.2%})")
