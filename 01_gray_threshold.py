import cv2
img = cv2.imread("test.jpg")
if img is None:
    print("读图失败，请检查路径")
else:
    print(img.shape)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    print(gray.shape)
    ret, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    cv2.imwrite("gray.jpg", gray)
    cv2.imwrite("binary.jpg", binary)
    cv2.imshow("Binary", binary)
    cv2.waitKey(0)