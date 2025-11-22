#test.py
import cv2

for i in range(5):  # check first 5 possible devices
    cap = cv2.VideoCapture(i)
    if cap.isOpened():
        print(f"✅ Camera {i} is available")
        cap.release()
    else:
        print(f"❌ Camera {i} not found")
