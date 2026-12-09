import numpy as np
import cv2
import streamlit as st
from vision_core import inspect_image
from vision_core import inspect_canny
from vision_core import inspect_rotated
from vision_core import inspect_uneven
from vision_core import inspect_fft_scratch
st.title("OpenCV 网页专用")

mode = st.sidebar.selectbox("选择检测引擎", ["二值阈值法", "Canny边缘闭合法", "旋转框与角度测量法", "不均光照洗图对比", "FFT去刀纹抓划痕"])
if mode != "不均光照洗图对比":
    px_per_mm = st.sidebar.number_input("比例尺（像素/mm）", min_value=0.1, value=10.0, step=0.5)
if mode == "二值阈值法":
    thresh_val =st.sidebar.slider("二值化阈值", 0, 255, 203)
    min_area = st.sidebar.slider("最小面积", 0, 5000, 1000, step=50)
elif mode == "不均光照洗图对比":
    bg_blur = st.sidebar.slider("估光大高斯核(奇数)", 31, 151, 101, step=10)
    bil_sigma = st.sidebar.slider("双边保边滤波强度", 15, 75, 35, step=5)
elif mode == "FFT去刀纹抓划痕":
    peak_thresh = st.sidebar.slider("频谱亮星抓捕阈值", 140, 230, 180, step=5)
    notch_radius = st.sidebar.slider("挖洞消除半径", 2, 30, 10, step=2)
    bhat_thresh = st.sidebar.slider("黑帽划痕阈值", 10, 80, 30, step=5)
    min_ratio = st.sidebar.slider("划痕最小长宽比", 2.0, 30.0, 10.0, step=1.0)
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
    if mode == "不均光照洗图对比":
        bad_bin, clean_bin, med, bad_pct, clean_pct = inspect_uneven(img, bg_blur, bil_sigma=bil_sigma)
        m1, m2 = st.columns(2)
        m1.metric("未洗图直接 Otsu 白色占比", f"{bad_pct}%")
        m2.metric("4步洗图后白色占比", f"{clean_pct}%", delta=f"{round(clean_pct - bad_pct, 1)}%")
        c1, c2, c3 = st.columns(3)
        c1.image(bad_bin, caption="❌ 未洗图直接 Otsu（半边糊死）")
        c2.image(med, caption="🧹 平场+双边+中值后灰度图")
        c3.image(clean_bin, caption="✅ 洗图后同款 Otsu（暗角还原）")
        st.info("工程提示：本模式用于解决打光不均下的缺陷定位与 OCR 前处理；高精度尺寸测量请用亚像素灰度梯度方法。")
    elif mode == "FFT去刀纹抓划痕":
        mag_vis, restored, bhat_bin, result, count, records, star_cnt = inspect_fft_scratch(
            img, peak_thresh=peak_thresh, notch_radius=notch_radius,
            bhat_thresh=bhat_thresh, min_ratio=min_ratio
        )
        m1, m2 = st.columns(2)
        m1.metric("频谱抓到周期星点数", star_cnt)
        m2.metric("检出细长划痕数", count)
        c1, c2, c3 = st.columns(3)
        c1.image(mag_vis, caption="1. 频谱雷达图（青圈保护中心 / 红圈抓周期星）", channels="BGR")
        c2.image(restored, caption="2. FFT 点杀+柔边洗净图")
        c3.image(result, caption="3. 黑帽+长宽比单抓斜划痕", channels="BGR")
        for row in records:
            row["宽(mm)"] = round(row["宽(px)"] / px_per_mm, 2)
            row["高(mm)"] = round(row["高(px)"] / px_per_mm, 2)
        if records:
            st.subheader("📏 划痕尺寸测量清单")
            st.dataframe(records)
    else:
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
