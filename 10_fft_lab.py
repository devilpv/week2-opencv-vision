import cv2
import numpy as np
img = cv2.imread("1.jpg",0)
if img is  None:
    print("没图")
else:
    blur_fail = cv2.GaussianBlur(img, (15, 15), 0)
    f = np.fft.fft2(img)
    fshift = np.fft.fftshift(f)
    mag = cv2.normalize(np.log(np.abs(fshift) + 1), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # 1. 在中心挖掉半径20的保护区，避免等下把“整板亮度底色”当成干扰点删掉
    h, w = img.shape
    cy, cx = h // 2, w // 2
    mag_search = mag.copy()
    cv2.circle(mag_search, (cx, cy), 20, 0, -1)

    # 2. 自动找出保护区外面、亮度超过 190 的周期刀纹亮星坐标 (返回 y行, x列)
    ys, xs = np.where(mag_search > 180)
    print("抓到周期亮星数量:", len(xs), "坐标(x,y):", list(zip(xs.tolist(), ys.tolist())))

    # 3. 造一张全 1 的“通电板”(1=放行, 0=断电)，只在抓到的亮星处画半径 10 的黑洞 (0)，并高斯柔边防振铃水波纹
    mask = np.ones_like(img, dtype=np.float32)
    for py, px in zip(ys, xs):
        cv2.circle(mask, (int(px), int(py)), 10, 0, -1)
    mask = cv2.GaussianBlur(mask, (15, 15), 0)

    # 4. 相乘拉闸熄灭刀纹能量 -> 倒序搬回四角 -> 逆变换变回正常灰度图
    f_clean = fshift * mask
    back = np.fft.ifft2(np.fft.ifftshift(f_clean))
    restored = np.clip(np.abs(back), 0, 255).astype(np.uint8)

    # 5. 黑帽滤波把暗划痕变成纯白线 + 二值化 + RETR_LIST 抓内层轮廓
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    bhat = cv2.morphologyEx(restored, cv2.MORPH_BLACKHAT, kernel)
    _, bhat_bin = cv2.threshold(bhat, 30, 255, cv2.THRESH_BINARY)
    contours, hierarchy = cv2.findContours(bhat_bin, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    # 6. 用最小外接旋转框的长宽比过滤正常字符/方框，精准单抓斜划痕
    result = cv2.cvtColor(restored, cv2.COLOR_GRAY2BGR)
    for c in contours:
        area = cv2.contourArea(c)
        if area > 100:
            rect = cv2.minAreaRect(c)
            (rcx, rcy), (rw, rh), angle = rect
            if min(rw, rh) > 0:
                ratio = max(rw, rh) / min(rw, rh)
                if ratio > 10 and max(rw, rh) > 80:
                    box = np.int32(cv2.boxPoints(rect))
                    cv2.drawContours(result, [box], 0, (0, 0, 255), 2)
                    x, y, _, _ = cv2.boundingRect(box)
                    cv2.putText(result, f"Scratch L:{int(max(rw, rh))}px R:{ratio:.1f}",
                                (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)

    cv2.imshow("1_raw", img)
    cv2.imshow("bhat_bin", bhat_bin)
    cv2.imshow("5_fft_restored", restored)
    cv2.imshow("6_scratch_detected", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()