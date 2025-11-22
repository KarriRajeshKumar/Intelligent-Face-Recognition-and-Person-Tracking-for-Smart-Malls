
---

## 🏬 Intelligent Facial Recognition and Real-Time Person Tracking System for Smart Malls

### 📘 Project Overview

This project implements an **AI-driven intelligent facial recognition and real-time person tracking system** designed for **smart malls**.
It uses **YOLO for face detection**, **ArcFace for facial embeddings**, and **FAISS for similarity-based identification**.
The system enables:

* Continuous **registration** of new visitors
* **Real-time identification** across multiple cameras
* **Entry and exit time logging** per person and per camera
* Full **tracking of movement paths** inside the mall
* **Automatic data reset** and cleanup

---

## 📂 Folder Structure

```
project/
│
├── register.py                # Registers new persons (captures photos + generates embeddings)
├── recognize.py               # Recognizes persons across cameras in real time
├── reset.py                   # Clears all data, embeddings, and logs
├── path.py                    # Extracts and prints camera movement path (Camera_0 → Camera_1)
├── models/
│   ├── arcface_r100.onnx       
│   ├── yolov8n-face-lindev.pt  
│   
├── entrance/
│   ├── data/
│   │   ├── raw_photos/        # Original photos captured during registration
│   │   ├── augmented_photos/  # Augmented versions of captured photos
│   │   ├── embeddings/        # Stores FAISS index + label files
│   │   └── id_counter.json    # Tracks the next available person ID
│   │
│   ├── arcface_embedder.py    # Extracts embeddings using ArcFace model
│   ├── augment_photos.py      # Performs data augmentation on registered images
│   ├── capture_photos.py      # Captures photos for each new person
│   ├── faiss_index.py         # Handles FAISS index creation, search, and saving
│   ├── generate_embeddings.py # Generates and stores mean embeddings for each person
│   ├── id_manager.py          # Manages person ID generation and reset
│   └── yolo_detector.py       # Detects faces using YOLO model
│
├── inner_cameras/
│   ├── logs/
│   │   └── {person_id}.json   # Logs entry & exit times for each camera per person
│   │
│   ├── arcface_embedder.py    # Embedding generator for recognition phase
│   ├── faiss_index.py         # Loads FAISS index for recognition
│   ├── log_recognition.py     # Logs camera entry/exit only when the person switches cameras
│   ├── recognize_inner.py     # Real-time multi-camera recognition
│   └── yolo_detector.py       # YOLO-based face detection for recognition
│
├── requirements.txt           # Lists all dependencies
└── README.txt                 # This documentation file
```

---

## ⚙️ System Workflow

### 🧍 Registration Phase

1. Run:


   python register.py
   

2. Captures multiple(3) images of the person.
3. Performs data augmentation → generates embeddings → stores them in a FAISS index.

---

### 🎥 Recognition Phase

1. Run:

   
   python recognize.py
   

2. The system identifies known individuals from multiple camera sources.
3. Logs include:

   * Entry and exit times for each camera
   * Camera switching detection
   * Separate JSON log per person

---

### 🧾 Example Log (`inner_cameras/logs/1.json`)

```json
[
    {
        "camera": "Camera_0",
        "entry_time": "2025-10-14 13:20:29",
        "exit_time": "2025-10-14 13:20:34"
    },
    {
        "camera": "Camera_1",
        "entry_time": "2025-10-14 13:20:40",
        "exit_time": "2025-10-14 13:20:43"
    }
]
```

---

### 🧭 Extract Movement Path

To display the movement sequence of a specific person:


python path.py


Output Example:


Camera_0  --->  Camera_1


---

### 🧹 Reset System

To delete all data, logs, and embeddings:


python reset.py


This performs:

* ID counter reset
* Deletion of all photos, augmentations, and embeddings
* Cleanup of all logs
* Recreation of clean directory structure

---

## 🧩 Dependencies

Install all libraries using:


pip install -r requirements.txt


Typical dependencies include:

opencv-python
numpy
faiss-cpu
torch
torchvision


---

## 🧠 Key Features

✅ Multi-camera face tracking
✅ Real-time recognition
✅ Auto ID assignment for new registrations
✅ Camera-specific entry and exit logging
✅ Path extraction for movement tracking
✅ Complete data reset functionality

---

## 🏗️ Future Enhancements

* Integration with mall analytics dashboards
* Centralized database for multi-node tracking
* Live heatmaps for visitor density
* Face-based personalized advertisements

---

## 👨‍💻 Developed By

**Durga Sairam**
Project: *Intelligent Facial Recognition and Real-Time Person Tracking System for Smart Malls*

-----