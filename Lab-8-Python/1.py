import cv2

img = cv2.imread("variant-3.jpeg")

hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
cv2.imwrite("variant-33_hsv_result.jpg", hsv)
result_img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

cv2.imwrite("variant-3_hsv_result.jpg", result_img)
