import cv2
import numpy as np
def inspect_image(img, thresh_val, min_area):
    records = []
    
    # 1. 拷贝画布 result = img.copy() -> 转灰度 -> 高斯滤波
    result = img.copy() 
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    # 2. 二值化改回手动阈值变量（去掉 OTSU，方便后面拉滑块实时调节）：
    
    #    ret, binary = cv2.threshold(blurred, thresh_val, 255, cv2.THRESH_BINARY_INV)
    ret, binary = cv2.threshold(blurred, thresh_val, 255, cv2.THRESH_BINARY_INV)
    # 3. 找轮廓 -> 用 if area > min_area: 过滤 -> 画绿框 + putText 打红字标签
    contours, hierarchy = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    print(len(contours))
    valid_count = 0
    for c in contours: 
        area = cv2.contourArea(c)
        if area > min_area:
            valid_count += 1
            print(area)
            x, y, w, h = cv2.boundingRect(c)  # 左上角 x, y 以及宽 w, 高 h
            cv2.rectangle(result, (x, y), (x + w, y + h), (0, 255, 0), 2)
            label = f"W:{w} H:{h} A:{int(area)}"
            records.append({
                "编号": valid_count,
                "宽(px)": w,
                "高(px)": h,
                "面积(px²)": int(area)
            })
            cv2.putText(result, label, (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            
    return binary, result, valid_count, records
def inspect_canny(img, low_thresh, high_thresh, min_area,size):
    valid_count =0
    records = []
    result = img.copy()
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)   
    blurred = cv2.GaussianBlur(gray,(size,size),0)
    edges = cv2.Canny(blurred, low_thresh,high_thresh)
    kernel = np.ones((3, 3), np.uint8)
    edges1 = cv2.dilate(edges, kernel, iterations=1)
    closed = cv2.morphologyEx(edges1, cv2.MORPH_CLOSE, kernel) 
    contours, hierarchy = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE) 
    for c in contours: 
                area = cv2.contourArea(c)
                if area > min_area:
                    valid_count += 1
                    print(area)
                    x, y, w, h = cv2.boundingRect(c)  # 左上角 x, y 以及宽 w, 高 h
                    cv2.rectangle(result, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    label = f"W:{w} H:{h} A:{int(area)}"
                    records.append({
                        "编号": valid_count,
                        "宽(px)": w,
                        "高(px)": h,
                        "面积(px²)": int(area)
                    })
                    cv2.putText(result, label, (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    return closed, result, valid_count, records

def inspect_rotated(img, low_thresh, high_thresh, min_area, size, hero_area=50000):
     color =(0,0,0)
     valid_count =0
     records = []
     kind =""
     result = img.copy()
     gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
     
     blurred = cv2.GaussianBlur(gray,(size,size),0)
     edges = cv2.Canny(blurred, low_thresh,high_thresh)
     kernel = np.ones((3, 3), np.uint8)
     edges1 = cv2.dilate(edges, kernel, iterations=1)
     closed = cv2.morphologyEx(edges1, cv2.MORPH_CLOSE, kernel) 
     contours, hierarchy = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE) 
     for c in contours: 
         area = cv2.contourArea(c)
         if area > min_area:
            rect = cv2.minAreaRect(c)          # 返回 ((中心x, 中心y), (宽rw, 高rh), 旋转角度angle)
            box = cv2.boxPoints(rect)          # 把旋转框变成 4 个角点坐标
            box = np.int32(box)                # 转成整数画图
            x, y, _, _ = cv2.boundingRect(box)                
            valid_count += 1
            print(area)
            center, (rw, rh), angle = rect
            if area > hero_area: 
                color=(0,0,255)
                kind ="大目标"
            else:
                color=(0,255,0) 
                kind ="小目标"
            records.append({
                "编号": valid_count,
                "宽(px)": int(rw),
                "高(px)": int(rh),
                "面积(px²)": int(area),
                "角度(°)": round(angle, 1),
                "类别": kind
            })       
            cv2.drawContours(result, [box], 0, color, 2)
            label= f"Ang:{angle:.1f}"
            cv2.putText(result, label, (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
     return closed, result, valid_count, records    

if __name__ == "__main__":
    img = cv2.imread("test.jpg")
    if img is None:
        print("读图失败，请检查路径")
    else:    
        binary, result, count, records = inspect_image(img, 203, 1000)
        print(count)
        print(records)
        cv2.imwrite("result_hud.jpg",result)       
        cv2.imshow("Reslut",result)
        cv2.waitKey(0)