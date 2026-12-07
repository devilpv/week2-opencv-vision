import cv2
import numpy as np
img = cv2.imread("canny_character.jpg")

if img is None:
    print("没图")
else:
    color =(0,0,0)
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
            rect = cv2.minAreaRect(c)          # 返回 ((中心x, 中心y), (宽rw, 高rh), 旋转角度angle)
            box = cv2.boxPoints(rect)          # 把旋转框变成 4 个角点坐标
            box = np.int32(box)                # 转成整数画图
            x, y, _, _ = cv2.boundingRect(box)                
            valid_count += 1
            print(area)
            center, (rw, rh), angle = rect
            if area > 50000: 
                color=(0,0,255)
            else:
                color=(0,255,0)     
            cv2.drawContours(result, [box], 0, color, 2)
            label= f"Ang:{angle:.1f}"
            cv2.putText(result, label, (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    print(valid_count) 
    cv2.imwrite("rotated_result.jpg",result)
    cv2.imshow("Reasult",result)
    cv2.waitKey(0)
       
            
