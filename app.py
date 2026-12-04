import numpy as np
import cv2
import streamlit as st
from vision_core import inspect_image
from vision_core import inspect_canny
st.title("OpenCV 网页专用")

mode = st.sidebar.selectbox("选择检测引擎", ["二值阈值法", "Canny边缘闭合法"])
if mode == "二值阈值法":
    thresh_val =st.sidebar.slider("二值化阈值", 0, 255, 203)
else:
    low_thresh =st.sidebar.slider("低阈值",0,255,30)
    high_thresh =st.sidebar.slider("高阈值",0,255,150)
min_area = st.sidebar.slider("最小面积", 0, 5000, 1000, step=50)
uploaded_img = st.file_uploader("📷 快速看图", type=["jpg", "jpeg", "png"])
if uploaded_img is not None:
    
    st.image(uploaded_img, caption="已加载图片", width=300)
    file_bytes = np.frombuffer(uploaded_img.getvalue(), np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if mode == "二值阈值法":
        binary, result, count = inspect_image(img, thresh_val, min_area)
    else:
        binary, result, count = inspect_canny(img, low_thresh, high_thresh, min_area)
    st.metric("检出目标数量", count)
    col1, col2 = st.columns(2)
    col1.image(binary, caption="过程掩膜图")
    col2.image(result, caption="框选结果图", channels="BGR")
