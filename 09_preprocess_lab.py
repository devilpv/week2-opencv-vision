import cv2
import numpy as np
img = cv2.imread("uneven_metal.jpg")
if img is None:
    print("没图")
else:
    gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    # 1. 大核高斯估光——用 101×101 超大模糊核把字和划痕全抹平，只留下“左暗右亮”的纯光照分布底图
    bg = cv2.GaussianBlur(gray, (101, 101), 0)
    # 2. 平场除法矫正——原图 ÷ 光照底图（暗部除小值变亮、亮部除大值压平，消除阴阳脸）；scale=220 控制整体亮度目标值
    flat = cv2.divide(gray, bg, scale=220)
    # 3. 保边双边滤波——直径7、颜色容差35、空间容差35；只擦掉反差小的金属拉丝纹，保留反差大的字符/划痕锐利边界
    bil = cv2.bilateralFilter(flat, 7, 35, 35)
    # 4. 3×3 轻度中值滤波——专门拔掉双边滤波后残留的零星孤立小麻点，同时尽量不折断 A12-07 细笔画
    med = cv2.medianBlur(bil, 3)
    # 5. (备选方案) CLAHE 局部对比度增强——把图切为 8×8 小格各自拉伸对比度，clipLimit=3.0 限制噪点不过度放大
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    # 6. 两组对照二值化——用同一套 Otsu 自动阈值，对比“未加中值滤波 bil”和“加了中值滤波 med”的清噪效果
    ret,bad_bin = cv2.threshold(bil, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ret,clean_bin = cv2.threshold(med, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    cv2.imshow("flat",med)
    cv2.imshow("clean_bin",clean_bin)   
    cv2.imshow("Bad_bin",bad_bin) 
    cv2.waitKey(0)