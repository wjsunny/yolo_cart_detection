import streamlit as st

st.title("Parking Station 2")

st.sidebar.header("Model Configurations")
model = st.sidebar.selectbox("Select Model", ['yolov8m'])
confidence_value = float(st.sidebar.slider("Select Model Confidence Value", 0.25, 1.0))
source_img = st.sidebar.file_uploader(
    "Choose an Image...", type = ("jpg", "png", "jpeg")
)