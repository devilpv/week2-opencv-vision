import cv2
import numpy as np
img = cv2.imread("test.jpg")

if img is None:
    print("没有图")
else:
    result = img.copy()
    result1 = img.copy()
    valid_count = 0
    valid_count2 = 0
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    ret, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours1, hierarchy1 = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    print(len(contours1))
    kernel = np.ones((3, 3), np.uint8)
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
    contours2, hierarchy2 = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    print(len(contours2))
    for c in contours1: 
            area = cv2.contourArea(c)
            if area > 1000:
                valid_count += 1
                print(area)
                x, y, w, h = cv2.boundingRect(c)  # 左上角 x, y 以及宽 w, 高 h
                cv2.rectangle(result, (x, y), (x + w, y + h), (0, 255, 0), 2)
    print(valid_count)
    cv2.imwrite("result_boxes.jpg",result)
    cv2.imshow("result ",result)
    cv2.waitKey(0)
    for c in contours2: 
                area = cv2.contourArea(c)
                if area > 1000:
                    valid_count2 += 1
                    print(area)
                    x, y, w, h = cv2.boundingRect(c)  # 左上角 x, y 以及宽 w, 高 h
                    cv2.rectangle(result1, (x, y), (x + w, y + h), (0, 255, 0), 2)
    print(valid_count2)
    cv2.imwrite("result1_boxes.jpg",result1)
    cv2.imshow("opened ",result1)
    cv2.waitKey(0)

