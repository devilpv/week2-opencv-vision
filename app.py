import numpy as np
import cv2
import streamlit as st
from vision_core import inspect_image
st.title("OpenCV 网页专用")
thresh_val =st.sidebar.slider("二值化阈值", 0, 255, 203)
min_area = st.sidebar.slider("最小面积", 0, 5000, 1000, step=50)
uploaded_img = st.file_uploader("📷 快速看图", type=["jpg", "jpeg", "png"])
if uploaded_img is not None:
    st.image(uploaded_img, caption="已加载图片", width=300)
    file_bytes = np.frombuffer(uploaded_img.getvalue(), np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    binary, result, count = inspect_image(img, thresh_val, min_area)
    st.metric("检出目标数量", count)
    st.image(binary,"Binary")
    st.image(result,"Result", channels="BGR")
