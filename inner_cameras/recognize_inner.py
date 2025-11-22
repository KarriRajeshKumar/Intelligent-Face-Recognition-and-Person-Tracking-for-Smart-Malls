
# inner_cameras/recognize_inner.py
from .arcface_embedder import ArcFaceEmbedder
from .faiss_index import FaceIndex
from .yolo_detector import YOLOFaceDetector
import cv2, numpy as np, os, faiss, time
from .log_recognition import log_camera_activity, close_active_sessions

def recognize_inner():
    detector = YOLOFaceDetector()
    embedder = ArcFaceEmbedder()
    index = FaceIndex()
    
    print(f"📦 Loaded FAISS index entries: {index.index.ntotal}")
    print(f"📦 Loaded labels: {index.person_ids}")

    cams = [cv2.VideoCapture(0),cv2.VideoCapture(1)]
    if not all([cam.isOpened() for cam in cams]):
        print("❌ One or more cameras failed to open.")
        return

    while True:
        for idx, cam in enumerate(cams):
            ret, frame = cam.read()
            if not ret:
                continue

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            boxes = detector.detect_faces(rgb_frame)

            if len(boxes) == 0:
                cv2.putText(frame, "No face detected", (50,50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
            else:
                for box in boxes:
                    x1, y1, x2, y2 = box
                    face = frame[y1:y2, x1:x2]

                    emb = embedder.get_embedding(face).flatten().astype(np.float32)
                    faiss.normalize_L2(emb.reshape(1,-1))

                    if index.index.ntotal > 0:
                        D, I = index.index.search(emb.reshape(1,-1), 1)
                        person_id = index.person_ids[I[0][0]]
                        score = D[0][0]
                        print(f"🔎 FAISS search — ID: {person_id}, Similarity: {score:.4f}")

                        # Adjust threshold
                        if score > 0.45:
                            text = f"ID: {person_id} ({score:.2f})"
                            log_camera_activity(person_id, f"Camera_{idx}")
                        else:
                            text = f"Unknown ({score:.2f})"
                    else:
                        text = "Unknown"

                    cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
                    cv2.putText(frame, text, (x1, y1-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

            cv2.imshow(f"Camera {idx}", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    for cam in cams:
        cam.release()
    cv2.destroyAllWindows()
    close_active_sessions()


