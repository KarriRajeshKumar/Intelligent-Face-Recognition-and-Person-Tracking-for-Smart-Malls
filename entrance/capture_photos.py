# # # capture_photos.py
import cv2
import os
from .yolo_detector import YOLOFaceDetector

RAW_PATH = "entrance/data/raw_photos"

def capture_photos(person_id, num_photos=3):
    """
    Capture photos for a given person ID using a webcam.
    Crops detected faces and saves them directly.
    """
    save_path = os.path.join(RAW_PATH, str(person_id))
    os.makedirs(save_path, exist_ok=True)

    detector = YOLOFaceDetector()
    
    # Try multiple camera indices until one works
    cap = None
    for camera_idx in range(3):  # Try cameras 0, 1, 2
        cap = cv2.VideoCapture(camera_idx)
        if cap.isOpened():
            # Test if we can actually read from it
            ret, _ = cap.read()
            if ret:
                break
            else:
                cap.release()
                cap = None
        else:
            if cap:
                cap.release()
            cap = None
    
    if cap is None or not cap.isOpened():
        print("❌ Error: No camera found. Please connect a webcam and try again.")
        return
    
    count = 0

    print("\n📸 Instructions:")
    print("Press 'c' to capture a photo (face must be inside the box)")
    print("Press 'q' to quit early\n")

    while count < num_photos:
        ret, frame = cap.read()
        if not ret:
            continue

        # Detect faces on the live frame
        boxes = detector.detect_faces(frame)

        # Draw bounding boxes
        for box in boxes:
            x1, y1, x2, y2 = box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Show message if no face detected
        if not boxes:
            cv2.putText(frame, "No face detected", (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        # Display the live feed
        cv2.imshow(f"Capture Photos for {person_id}", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('c'):  # Capture photo
            if boxes:
                x1, y1, x2, y2 = boxes[0]  # Take first detected face
                face_crop = frame[y1:y2, x1:x2]  # Crop the face
                cv2.imwrite(os.path.join(save_path, f"{count+1}.jpg"), face_crop)
                count += 1
                print(f"✅ Photo {count}/{num_photos} saved at {save_path}")
            else:
                print("⚠️ No face detected! Try again.")

        elif key == ord('q'):  # Quit early
            print("🛑 Capture stopped by user.")
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n✅ Finished capturing {count} photos for {person_id}")
