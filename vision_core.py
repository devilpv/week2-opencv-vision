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

def inspect_uneven(img, bg_blur=101, bil_d=7, bil_sigma=35):
    """平场除法 + 保边双边滤波 + 轻度中值去噪对比流水线（用于不均打光前处理，不硬套轮廓框）"""
    if bg_blur % 2 == 0:
        bg_blur += 1
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    bg = cv2.GaussianBlur(gray, (bg_blur, bg_blur), 0)
    flat = cv2.divide(gray, bg, scale=220)
    bil = cv2.bilateralFilter(flat, bil_d, bil_sigma, bil_sigma)
    med = cv2.medianBlur(bil, 3)

    _, bad_bin = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    _, clean_bin = cv2.threshold(med, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    bad_noise_pct = round(float(np.mean(bad_bin == 255) * 100), 1)
    clean_noise_pct = round(float(np.mean(clean_bin == 255) * 100), 1)
    return bad_bin, clean_bin, med, bad_noise_pct, clean_noise_pct

def inspect_fft_scratch(img, peak_thresh=180, notch_radius=10, bhat_thresh=30, min_ratio=10.0, min_len=80):
    """2D FFT 频域点杀周期斜纹 + 高斯柔边 + 黑帽旋转长宽比专抓划痕"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)
    mag = cv2.normalize(np.log(np.abs(fshift) + 1), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    h, w = gray.shape
    cy, cx = h // 2, w // 2
    mag_search = mag.copy()
    cv2.circle(mag_search, (cx, cy), 20, 0, -1)

    ys, xs = np.where(mag_search > peak_thresh)
    mask = np.ones_like(gray, dtype=np.float32)
    for py, px in zip(ys[:200], xs[:200]):
        cv2.circle(mask, (int(px), int(py)), notch_radius, 0, -1)
    mask = cv2.GaussianBlur(mask, (15, 15), 0)

    mag_vis = cv2.cvtColor(mag, cv2.COLOR_GRAY2BGR)
    cv2.circle(mag_vis, (cx, cy), 20, (255, 220, 0), 2)
    for py, px in zip(ys[:30], xs[:30]):
        cv2.circle(mag_vis, (int(px), int(py)), max(notch_radius, 6), (0, 0, 255), 2)

    f_clean = fshift * mask
    back = np.fft.ifft2(np.fft.ifftshift(f_clean))
    restored = np.clip(np.abs(back), 0, 255).astype(np.uint8)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    bhat = cv2.morphologyEx(restored, cv2.MORPH_BLACKHAT, kernel)
    _, bhat_bin = cv2.threshold(bhat, bhat_thresh, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(bhat_bin, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    result = cv2.cvtColor(restored, cv2.COLOR_GRAY2BGR)
    valid_count = 0
    records = []
    for c in contours:
        area = cv2.contourArea(c)
        if area > 100:
            rect = cv2.minAreaRect(c)
            _, (rw, rh), angle = rect
            if min(rw, rh) > 0:
                long_s = max(rw, rh)
                short_s = min(rw, rh)
                ratio = long_s / short_s
                if ratio > min_ratio and long_s > min_len:
                    valid_count += 1
                    box = np.int32(cv2.boxPoints(rect))
                    cv2.drawContours(result, [box], 0, (0, 0, 255), 2)
                    x, y, _, _ = cv2.boundingRect(box)
                    cv2.putText(result, f"Scratch L:{int(long_s)}px R:{ratio:.1f}",
                                (x, max(y - 8, 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
                    records.append({
                        "编号": valid_count,
                        "宽(px)": round(short_s, 1),
                        "高(px)": round(long_s, 1),
                        "面积(px²)": int(area),
                        "长宽比": round(ratio, 1),
                        "角度(°)": round(angle, 1)
                    })
    return mag_vis, restored, bhat_bin, result, valid_count, records, len(xs)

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