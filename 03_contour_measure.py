import cv2
img = cv2.imread("test.jpg")
result = img.copy()  # 拷贝一份彩图专门用来画绿框，不破坏原图（注意别画在黑白图 binary 上，单通道画不出彩色！）

if img is None:
    print("读图失败，请检查路径")
else:
    print(img.shape)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    ret, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, hierarchy = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    print(len(contours))
    valid_count = 0
    for c in contours: 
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
    
