import numpy as np
import cv2
import streamlit as st
from vision_core import inspect_image
from vision_core import inspect_canny
from vision_core import inspect_rotated
st.title("OpenCV 网页专用")

mode = st.sidebar.selectbox("选择检测引擎", ["二值阈值法", "Canny边缘闭合法", "旋转框与角度测量法"])
px_per_mm = st.sidebar.number_input("比例尺（像素/mm）", min_value=0.1, value=10.0, step=0.5)
if mode == "二值阈值法":
    thresh_val =st.sidebar.slider("二值化阈值", 0, 255, 203)
else:
    low_thresh =st.sidebar.slider("低阈值",0,255,30)
    high_thresh =st.sidebar.slider("高阈值",0,255,150)
    size=st.sidebar.slider("模糊核大小(奇数)", 1, 15, 5, step=2)

min_area = st.sidebar.slider("最小面积", 0, 5000, 1000, step=50)
uploaded_img = st.file_uploader("📷 快速看图", type=["jpg", "jpeg", "png"])
if uploaded_img is not None:
    
    st.image(uploaded_img, caption="已加载图片", width=300)
    file_bytes = np.frombuffer(uploaded_img.getvalue(), np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if mode == "二值阈值法":
        binary, result, count, records = inspect_image(img, thresh_val, min_area)
    elif mode == "Canny边缘闭合法":
        binary, result, count, records = inspect_canny(img, low_thresh, high_thresh, min_area,size)
    elif mode == "旋转框与角度测量法":
        binary, result, count, records = inspect_rotated(img, low_thresh, high_thresh, min_area, size, hero_area=50000)
    st.metric("检出目标数量", count)
    col1, col2 = st.columns(2)
    col1.image(binary, caption="过程掩膜图")
    col2.image(result, caption="框选结果图", channels="BGR")
    for row in records:
        row["宽(mm)"] = round(row["宽(px)"] / px_per_mm, 2)
        row["高(mm)"] = round(row["高(px)"] / px_per_mm, 2)
    if records:
        st.subheader("📏 零件尺寸测量清单")
        st.dataframe(records)
