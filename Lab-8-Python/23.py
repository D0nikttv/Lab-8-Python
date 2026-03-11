

import cv2
import numpy as np

fly = cv2.imread("fly64.png", cv2.IMREAD_UNCHANGED)

# Подключаем словарь ArUco
aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

# Параметры детектора
params = cv2.aruco.DetectorParameters()

# Создаём детектор
detector = cv2.aruco.ArucoDetector(aruco_dict, params)

# Открываем камеру
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    if not ret:
        break

    h, w = frame.shape[:2]

    # Координаты центрального квадрата 200x200
    left = w // 2 - 100
    right = w // 2 + 100
    top = h // 2 - 100
    bottom = h // 2 + 100

    # Рисуем квадрат в центре экрана
    cv2.rectangle(frame, (left, top), (right, bottom), (255, 0, 0), 2)

    # Ищем ArUco метки
    corners, ids, rejected = detector.detectMarkers(frame)

    if ids is not None:
        # Рисуем найденные метки
        cv2.aruco.drawDetectedMarkers(frame, corners, ids)

        # Берём первую найденную метку
        pts = corners[0][0]

        # Находим центр метки
        cx = int((pts[0][0] + pts[1][0] + pts[2][0] + pts[3][0]) / 4)
        cy = int((pts[0][1] + pts[1][1] + pts[2][1] + pts[3][1]) / 4)

        # Рисуем точку в центре метки
        cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)

        # Выводим координаты в левом верхнем углу
        text = "Center: (" + str(cx) + ", " + str(cy) + ")"
        cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Проверяем, попадает ли центр метки в квадрат 200x200
        if left <= cx <= right and top <= cy <= bottom:
            cv2.putText(frame, "Marker inside square", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        else:
            cv2.putText(frame, "Marker outside square", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        # Наложение мухи
        fh, fw = fly.shape[:2]

        x = cx - fw // 2
        y = cy - fh // 2

        # Проверяем, чтобы муха не выходила за границы кадра
        if x >= 0 and y >= 0 and x + fw <= w and y + fh <= h:
            if fly.shape[2] == 4:
                alpha = fly[:, :, 3] / 255.0

                for c in range(3):
                    frame[y:y+fh, x:x+fw, c] = (
                        alpha * fly[:, :, c] +
                        (1 - alpha) * frame[y:y+fh, x:x+fw, c]
                    )

    cv2.imshow("Lab 3 variant", frame)

    key = cv2.waitKey(1)
    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()