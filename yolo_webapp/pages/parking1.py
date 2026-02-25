import streamlit as st
from src.parking_monitor import ParkingMonitor
from src.detector import Detector
from pathlib import Path
from PIL import Image
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
PARKING_CFG = str(ROOT_DIR / "src" / "parking_cfg"/ "parking1_slot_cfg.json")

st.title("Parking Station 1")

st.sidebar.header("Model Configurations")
model = st.sidebar.selectbox("Select Model", ['yolov8m'])
confidence_value = float(st.sidebar.slider("Select Model Confidence Value", 0.25, 1.0))

class_names = ['cart_empty', 'cart_loaded', 'sign_cart']

model_path = None
if model == "yolov8m":
    model_path = str(ROOT_DIR / "src" / "weights" / "yolov8m.pt")

if(model_path is not None):
    cart_detector = Detector(model_path, class_names, confidence_value)
parking = ParkingMonitor(PARKING_CFG)

def process_img(img, c_names):
    img_np = np.array(img)
    predict = cart_detector.detect(img=img_np)
    parking.load_parking_slots()
    
    img_result, parking_status = parking.process(img_np, predict, c_names)
    return img_result, parking_status

uploaded_file = None
img_result = None
parking_status = None
uploaded_file = st.sidebar.file_uploader(
"Choose an Image...", type = ("jpg", "png", "jpeg"), accept_multiple_files=True
)

selected_name = None

if uploaded_file:
    selected_name = st.sidebar.selectbox(
        "Select Image",
        list(uploaded_file)
    )

if selected_name:
    
    # try:
    #     if uploaded_file is not None:
    #         uploaded_image = Image.open(uploaded_file).convert("RGB")
    #         img_result, parking_status = process_img(uploaded_image, class_names)
    # except Exception as e:
    #         st.error("Error Occured While Opening the Image")
    #         st.error(e)
            
    if uploaded_file is not None:
            uploaded_image = Image.open(selected_name).convert("RGB")
            uploaded_image = uploaded_image.resize((640, 480))
            img_result, parking_status = process_img(uploaded_image, class_names)
            
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original Image")
        if uploaded_image is not None:
            st.image(uploaded_image)
    with col2:
        st.subheader("Parking Status")
        if img_result is not None:
            st.image(Image.fromarray(img_result))
            
    col3 = st.columns(1)[0]
    with col3:
        st.subheader("Result Json")
        if parking_status is not None:
            st.json(parking_status)
        

