from fastapi import FastAPI, Request, UploadFile, File, Form
from fastapi.responses import HTMLResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from typing import List
import uuid
import os
import shutil
import json
import numpy as np
import cv2
import time

# Reuse existing project modules
from entrance.id_manager import get_next_id
from entrance.augment_photos import augment_folder
from entrance.arcface_embedder import ArcFaceEmbedder
from entrance.faiss_index import FaceIndex
from entrance.yolo_detector import YOLOFaceDetector
from entrance.capture_photos import capture_photos
from entrance.generate_embeddings import register_person
from inner_cameras.log_recognition import log_camera_activity
from reset import reset_all_data


RAW_PATH = "entrance/data/raw_photos"
AUG_PATH = "entrance/data/augmented_photos"
EMB_PATH = "entrance/data/embeddings"
LOGS_PATH = "inner_cameras/logs"


app = FastAPI(title="Facial Recognition Web UI")

base_dir = os.path.dirname(__file__)
templates = Jinja2Templates(directory=os.path.join(base_dir, "templates"))
app.mount("/static", StaticFiles(directory=os.path.join(base_dir, "static")), name="static")
UPLOADS_DIR = os.path.join(base_dir, "uploads")


def ensure_dirs():
    os.makedirs(RAW_PATH, exist_ok=True)
    os.makedirs(AUG_PATH, exist_ok=True)
    os.makedirs(EMB_PATH, exist_ok=True)
    os.makedirs(LOGS_PATH, exist_ok=True)
    os.makedirs(UPLOADS_DIR, exist_ok=True)


# Simple token map for uploaded video paths
TOKEN_TO_VIDEO = {}


@app.get("/", response_class=HTMLResponse)
def dashboard(request: Request):
    ensure_dirs()
    # Counts
    try:
        index = FaceIndex()
        embeddings_count = int(index.index.ntotal)
        labels_count = len(index.person_ids)
    except Exception:
        embeddings_count = 0
        labels_count = 0

    registered_ids = [d for d in os.listdir(RAW_PATH) if d.isdigit()] if os.path.exists(RAW_PATH) else []
    logs_files = [f for f in os.listdir(LOGS_PATH) if f.endswith(".json")] if os.path.exists(LOGS_PATH) else []

    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "registered_count": len(registered_ids),
            "embeddings_count": embeddings_count,
            "labels_count": labels_count,
            "logs_count": len(logs_files),
            "timestamp": int(time.time()),
        },
    )


@app.get("/register", response_class=HTMLResponse)
def register_form(request: Request):
    return templates.TemplateResponse("register.html", {"request": request, "timestamp": int(time.time())})


@app.post("/register", response_class=HTMLResponse)
async def register_upload(request: Request, photos: List[UploadFile] = File(...)):
    ensure_dirs()
    person_id = get_next_id()
    save_path = os.path.join(RAW_PATH, str(person_id))
    os.makedirs(save_path, exist_ok=True)

    # Save uploaded images
    saved = 0
    for uf in photos:
        if not uf.filename:
            continue
        dst = os.path.join(save_path, f"{saved+1}_{os.path.basename(uf.filename)}")
        with open(dst, "wb") as f:
            shutil.copyfileobj(uf.file, f)
        saved += 1

    # Augment and generate mean embedding into FAISS
    if saved > 0:
        augment_folder(person_id, n=50)
        embedder = ArcFaceEmbedder()
        index = FaceIndex()
        aug_path = os.path.join(AUG_PATH, str(person_id))
        embeddings = []
        for img_name in os.listdir(aug_path):
            img_path = os.path.join(aug_path, img_name)
            img = cv2.imread(img_path)
            if img is None:
                continue
            emb = embedder.get_embedding(img)
            embeddings.append(emb.flatten())

        if embeddings:
            mean_emb = np.mean(embeddings, axis=0).astype(np.float32)
            # L2 normalize mean embedding
            norm = np.linalg.norm(mean_emb)
            if norm > 0:
                mean_emb = mean_emb / norm
            index.add_face(person_id, mean_emb)
            index.save()

    return templates.TemplateResponse(
        "register.html",
        {"request": request, "person_id": person_id, "saved": saved, "timestamp": int(time.time())},
    )


@app.post("/register/camera", response_class=HTMLResponse)
def register_camera(request: Request):
    """
    Starts camera-based registration using the existing backend flow:
    1) get_next_id -> 2) capture_photos (OpenCV window) -> 3) register_person
    This will open an OpenCV window on the server; use 'c' to capture and 'q' to quit.
    """
    ensure_dirs()
    person_id = get_next_id()
    capture_photos(person_id)
    register_person(person_id)
    return templates.TemplateResponse(
        "register.html",
        {"request": request, "person_id": person_id, "saved": 3, "timestamp": int(time.time())},
    )


@app.get("/recognize", response_class=HTMLResponse)
def recognize_form(request: Request):
    return templates.TemplateResponse("recognize.html", {"request": request, "timestamp": int(time.time())})


@app.post("/recognize", response_class=HTMLResponse)
async def recognize_upload(request: Request, photo: UploadFile = File(...)):
    detector = YOLOFaceDetector()
    embedder = ArcFaceEmbedder()
    index = FaceIndex()

    # Read image bytes
    data = await photo.read()
    img_array = np.frombuffer(data, dtype=np.uint8)
    frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

    result_text = "No face detected"
    score = None
    person_id = None

    if frame is not None:
        boxes = detector.detect_faces(frame)
        if boxes:
            x1, y1, x2, y2 = boxes[0]
            face = frame[y1:y2, x1:x2]
            emb = embedder.get_embedding(face).flatten().astype(np.float32)
            # L2 normalize
            norm = np.linalg.norm(emb)
            if norm > 0:
                emb = emb / norm
            if index.index.ntotal > 0:
                D, I = index.index.search(emb.reshape(1, -1), 1)
                score = float(D[0][0])
                try:
                    person_id = int(index.person_ids[I[0][0]])
                except Exception:
                    person_id = index.person_ids[I[0][0]]
                threshold = 0.55
                if score > threshold:
                    result_text = f"Match: ID {person_id} ({score:.2f})"
                    try:
                        log_camera_activity(person_id, "Upload")
                    except Exception:
                        pass
                else:
                    result_text = f"Unknown ({score:.2f})"
            else:
                result_text = "Index empty"

    return templates.TemplateResponse(
        "recognize.html",
        {
            "request": request,
            "result_text": result_text,
            "score": score,
            "person_id": person_id,
            "timestamp": int(time.time()),
        },
    )


@app.get("/recognize/live", response_class=HTMLResponse)
def recognize_live_page(request: Request):
    return templates.TemplateResponse("recognize_live.html", {"request": request})


def _annotate_frame(frame, detector: YOLOFaceDetector, embedder: ArcFaceEmbedder, index: FaceIndex, source_name: str = "LiveCam"):
    boxes = detector.detect_faces(frame)
    if boxes:
        for box in boxes:
            x1, y1, x2, y2 = box
            x1 = max(0, x1); y1 = max(0, y1); x2 = max(0, x2); y2 = max(0, y2)
            face = frame[y1:y2, x1:x2]
            if face.size == 0:
                continue
            emb = embedder.get_embedding(face).flatten().astype(np.float32)
            norm = np.linalg.norm(emb)
            if norm > 0:
                emb = emb / norm
            text = "Unknown"
            color = (0, 0, 255)
            if index.index.ntotal > 0:
                D, I = index.index.search(emb.reshape(1, -1), 1)
                score = float(D[0][0])
                pid = index.person_ids[I[0][0]]
                if score > 0.55:
                    text = f"ID {pid} ({score:.2f})"
                    color = (0, 255, 0)
                    try:
                        log_camera_activity(pid, source_name)
                    except Exception:
                        # Logging should not break the stream
                        pass
                else:
                    text = f"Unknown ({score:.2f})"
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, text, (x1, max(0, y1-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    else:
        cv2.putText(frame, "No face detected", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
    return frame


def _mjpeg_generator_from_capture(capture: cv2.VideoCapture, source_name: str = "LiveCam"):
    detector = YOLOFaceDetector()
    embedder = ArcFaceEmbedder()
    index = FaceIndex()
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frame = _annotate_frame(frame, detector, embedder, index, source_name)
        ret, jpeg = cv2.imencode('.jpg', frame)
        if not ret:
            continue
        frame_bytes = jpeg.tobytes()
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n")
    capture.release()


@app.get("/stream/live")
def stream_live():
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
            cap.release()
            cap = None
    
    if cap is None or not cap.isOpened():
        # Return a simple error response or redirect
        from fastapi.responses import PlainTextResponse
        return PlainTextResponse("No camera available. Please connect a webcam.", status_code=503)
    
    return StreamingResponse(_mjpeg_generator_from_capture(cap, "LiveCam"), media_type='multipart/x-mixed-replace; boundary=frame')


@app.get("/recognize/video", response_class=HTMLResponse)
def recognize_video_page(request: Request):
    return templates.TemplateResponse("recognize_video.html", {"request": request})


@app.post("/recognize/video", response_class=HTMLResponse)
async def recognize_video_upload(request: Request, video: UploadFile = File(...)):
    ensure_dirs()
    token = uuid.uuid4().hex
    dst = os.path.join(UPLOADS_DIR, f"{token}_{os.path.basename(video.filename)}")
    with open(dst, "wb") as f:
        shutil.copyfileobj(video.file, f)
    TOKEN_TO_VIDEO[token] = dst
    return templates.TemplateResponse("recognize_video.html", {"request": request, "token": token})


@app.get("/stream/video/{token}")
def stream_video(token: str):
    path = TOKEN_TO_VIDEO.get(token)
    if not path or not os.path.exists(path):
        return RedirectResponse("/recognize/video")
    cap = cv2.VideoCapture(path)
    source_name = f"Video:{os.path.basename(path)}"
    return StreamingResponse(_mjpeg_generator_from_capture(cap, source_name), media_type='multipart/x-mixed-replace; boundary=frame')


@app.get("/logs", response_class=HTMLResponse)
def list_logs(request: Request):
    ensure_dirs()
    persons = []
    if os.path.exists(LOGS_PATH):
        for f in os.listdir(LOGS_PATH):
            if f.endswith(".json"):
                pid = os.path.splitext(f)[0]
                persons.append(pid)
    return templates.TemplateResponse("logs.html", {"request": request, "persons": sorted(persons)})


@app.get("/logs/{person_id}", response_class=HTMLResponse)
def log_detail(request: Request, person_id: str):
    path = os.path.join(LOGS_PATH, f"{person_id}.json")
    entries = []
    if os.path.exists(path):
        try:
            with open(path, "r") as f:
                entries = json.load(f)
        except json.JSONDecodeError:
            entries = []
    # Compute movement path with consecutive dedupe
    cameras = [e.get("camera") for e in entries if "camera" in e]
    sequence = []
    for cam in cameras:
        if not sequence or sequence[-1] != cam:
            sequence.append(cam)
    return templates.TemplateResponse(
        "log_detail.html",
        {"request": request, "person_id": person_id, "entries": entries, "sequence": sequence},
    )


@app.get("/path", response_class=HTMLResponse)
def path_form(request: Request):
    return templates.TemplateResponse("path.html", {"request": request})


@app.post("/path", response_class=HTMLResponse)
def path_lookup(request: Request, person_id: str = Form(...)):
    path = os.path.join(LOGS_PATH, f"{person_id}.json")
    sequence = []
    if os.path.exists(path):
        try:
            with open(path, "r") as f:
                data = json.load(f)
            cams = [e.get("camera") for e in data if "camera" in e]
            for cam in cams:
                if not sequence or sequence[-1] != cam:
                    sequence.append(cam)
        except json.JSONDecodeError:
            sequence = []
    return templates.TemplateResponse("path.html", {"request": request, "lookup_id": person_id, "sequence": sequence})


@app.post("/reset")
def reset_action():
    reset_all_data()
    return RedirectResponse("/", status_code=303)


def get_app():
    return app


