import cv2
img = cv2.imread("test.jpg")
if img is None:
    print("读图失败，请检查路径")
else:
    print(img.shape)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    ret, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    cv2.imwrite("binary_otsu.jpg", binary)
    print(ret)
    cv2.imshow("Binary",binary)
    cv2.waitKey(0)