import cv2
import numpy as np

cap = cv2.VideoCapture(0,cv2.CAP_DSHOW)  # ganti dengan index kamera USB atau path
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # ===== Mask Orange =====
    lower_orange = np.array([10, 150, 100])
    upper_orange = np.array([25, 255, 255])
    mask_orange = cv2.inRange(hsv, lower_orange, upper_orange)

    # ===== Mask Hitam =====
    lower_black = np.array([0, 0, 0])
    upper_black = np.array([180, 255, 50])
    mask_black = cv2.inRange(hsv, lower_black, upper_black)

    # Bersihkan noise 
    mask_orange = cv2.morphologyEx(mask_orange, cv2.MORPH_OPEN, np.ones((7,7), np.uint8))
    mask_orange = cv2.morphologyEx(mask_orange, cv2.MORPH_CLOSE, np.ones((7,7), np.uint8))
    mask_black = cv2.morphologyEx(mask_black, cv2.MORPH_OPEN, np.ones((7,7), np.uint8))
    mask_black = cv2.morphologyEx(mask_black, cv2.MORPH_CLOSE, np.ones((7,7), np.uint8))

    # ===== Temukan kontur dan gambar bounding box =====
    count_orange = 0
    count_black = 0

    # Orange
    contours, _ = cv2.findContours(mask_orange, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > 2000:
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0,165,255), 2)  # oranye
            cv2.putText(frame, "Orange", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,165,255), 2)
            count_orange += 1

    # Hitam
    contours, _ = cv2.findContours(mask_black, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > 2000:
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0,0,0), 2)  # hitam
            cv2.putText(frame, "Black", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 2)
            count_black += 1

    # Tampilkan jumlah objek per warna
    cv2.putText(frame, f"Orange: {count_orange}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,165,255), 2)
    cv2.putText(frame, f"Black: {count_black}", (10,60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,0), 2)

    result = cv2.bitwise_and(frame, frame, mask=mask_orange+mask_black)
    cv2.imshow("Detected Colors", result)
    cv2.imshow("Original with Bounding Box", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
