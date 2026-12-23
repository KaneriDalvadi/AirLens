import streamlit as st
from streamlit_option_menu import option_menu
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# load resources
df = pd.read_csv("air_quality_dataset.csv")

with st.sidebar:
    selected = option_menu("Airlense",
    options=["Dashboard","Dataset","Project Description","Prediction"],
    menu_icon=["cloud"],
    icons=["house","table","info","graph-up"])
    
if selected=="Dashboard":
    st.header("Air lense")
    st.subheader("Project Description")
    
    total_records = len(df)
    avg_aqi_level = df["AQI_Level"].mean()
    total_country = df["Country"].nunique()
    total_city = df["City"].nunique()

    col1 , col2 , col3 , col4 = st.columns(4)

    col1.metric("Total Records",total_records)
    col2.metric("Avg AQI Level",avg_aqi_level)
    col3.metric("Total Country",total_country)
    col4.metric("Total City",total_city)

    st.divider()

    col5 , col6 = st.columns(2)

    with col5:
        st.subheader("Air quality status distribution")

        status_count = df["Air_Quality_Status"].value_counts()
        st.write(status_count)

    with col6:
        st.subheader("Data Visualization")
        plt.bar(status_count.index,status_count.values)
        st.pyplot(plt)

if selected=="Dataset":
    st.header("Dataset Overview")
    st.subheader("Below is the dataset of air quality prediction")

    st.dataframe(df)

    st.write("Rows: ",df.shape[0])
    st.write("Columns: ",df.shape[1])

    st.divider()

    st.subheader("Dataset Summary")
    st.write(df.describe())

if selected=="Project Description":
    st.header("Description")

    st.subheader("Air Quality Prediction – Project Description The Air Quality Prediction"
                 " project uses machine learning to predict the Air Quality Index (AQI) based"
                 " on environmental and pollutant data such as PM2.5, PM10, NO₂, SO₂, CO, temperature,"
                 " and humidity. The model is trained on historical air quality data to provide accurate "
                 "AQI predictions. A Streamlit web application allows users to enter pollutant values and "
                 "instantly view the predicted air quality, helping raise awareness and support better "
                 "environmental decision-making.")


if selected=="Prediction":

    le = LabelEncoder()

    df["Air_Quality_Status"] = le.fit_transform(df["Air_Quality_Status"])

    x = df[["AQI_Level","PM2_5","PM10","NO2","CO_Level"]]
    y = df["Air_Quality_Status"]

    xtrain , xtest , ytrain , ytest = train_test_split(x,y,test_size=0.2,random_state=42)

    model = RandomForestClassifier(n_estimators=100,random_state=42)

    model.fit(xtrain,ytrain)

    prediction = model.predict(xtest)

    accuracy = accuracy_score(ytest,prediction)

    st.header("Air Lense Prediction System")

    aqi_level = st.number_input("Enter AQI Level Value: ",value=100)
    pm2 = st.number_input("Enter PM2 Value: ",value=30)
    pm10 = st.number_input("Enter PM10 Value: ",value=30)
    no2 = st.number_input("Enter NO2 Value :",value=30)
    co2 = st.number_input("Enter CO2 Value: ",value=40)

    if st.button("Predict"):

        new_prediction = model.predict([[aqi_level,pm2,pm10,no2,co2]])

        st.success(f"Prediction for your value is : {le.inverse_transform(new_prediction)[0]} ")
        st.info(f"Model accuracy : {accuracy}")

    
    