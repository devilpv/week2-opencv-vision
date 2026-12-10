import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR

ocr = RapidOCR()
img = cv2.imread("ic_chip.jpg",0)
ret, binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
contours, hierarchy = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
for c in contours:
    if cv2.contourArea(c) > 50000:
        x, y, bw, bh = cv2.boundingRect(c)
        chip = img[y + 14 : y + bh - 14, x + 14 : x + bw - 14]
        nlm = cv2.fastNlMeansDenoising(chip, None, h=14, templateWindowSize=7, searchWindowSize=21)
        # bg = cv2.GaussianBlur(nlm, (101, 101), 0)
        # flat = cv2.divide(nlm, bg, scale=220)
        # _, clean = cv2.threshold(flat, 192, 255, cv2.THRESH_BINARY_INV)
        clean = cv2.adaptiveThreshold(nlm, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 41, 10)
        contours1, hierarchy = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c1 in contours1:
            if cv2.contourArea(c1) < 40:
                cv2.drawContours(clean, [c1], -1, 0, -1)

        # 第 3 关：给现代 OCR 引擎喂“轻度去颗粒灰度图 (h=8)”，保住 6 等细笔画灰阶，零乱码认出全行
        nlm_ocr = cv2.fastNlMeansDenoising(chip, None, h=8, templateWindowSize=7, searchWindowSize=21)
        vis = cv2.cvtColor(chip, cv2.COLOR_GRAY2BGR)
        result, _ = ocr(nlm_ocr)
        if result:
            for i, (box, text, score) in enumerate(result, start=1):
                print(f"第{i}行: {text}  (置信度: {score})")
                pts = np.int32(box)
                cv2.polylines(vis, [pts], True, (0, 255, 0), 2)
                tx, ty = int(box[0][0]), max(int(box[0][1]) - 5, 16)
                cv2.putText(vis, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)

cv2.imshow("chip", chip)
cv2.imshow("clean", clean)
cv2.imshow("ocr_result", vis)
cv2.waitKey(0)
cv2.destroyAllWindows()