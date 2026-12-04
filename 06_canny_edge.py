import cv2
import numpy as np
img = cv2.imread("test.jpg")

if img is None:
    print("没图")
else:
    valid_count =0
    result = img.copy()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    blurred = cv2.GaussianBlur(gray,(5,5),0)
    edges = cv2.Canny(blurred, 50,150)
    kernel = np.ones((3, 3), np.uint8)
    edges1 = cv2.dilate(edges, kernel, iterations=1)
    closed = cv2.morphologyEx(edges1, cv2.MORPH_CLOSE, kernel) 
    contours, hierarchy = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE) 
    for c in contours: 
                area = cv2.contourArea(c)
                if area > 1000:
                    valid_count += 1
                    print(area)
                    x, y, w, h = cv2.boundingRect(c)  # 左上角 x, y 以及宽 w, 高 h
                    cv2.rectangle(result, (x, y), (x + w, y + h), (0, 255, 0), 2)
    print(valid_count)
    cv2.imshow("Closed",closed)
    cv2.imshow("Result",result)
    cv2.waitKey(0)