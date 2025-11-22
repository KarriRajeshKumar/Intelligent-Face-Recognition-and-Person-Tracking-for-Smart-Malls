# 🎯 AI Facial Recognition Web Application

An intelligent facial recognition and real-time person tracking system with a modern web interface. This system uses **YOLO** for face detection, **ArcFace** for facial embeddings, and **FAISS** for fast similarity search.

![AI Facial Recognition](https://img.shields.io/badge/AI-Facial%20Recognition-green) ![Python](https://img.shields.io/badge/Python-3.8+-blue) ![FastAPI](https://img.shields.io/badge/FastAPI-Latest-teal) ![License](https://img.shields.io/badge/License-MIT-yellow)

## 📋 Table of Contents

- [Features](#-features)
- [Technology Stack](#-technology-stack)
- [Installation](#-installation)
- [Running the Application](#-running-the-application)
- [Web Interface Guide](#-web-interface-guide)
- [API Endpoints](#-api-endpoints)
- [Project Structure](#-project-structure)
- [Usage Examples](#-usage-examples)
- [Troubleshooting](#-troubleshooting)
- [Contributing](#-contributing)

## ✨ Features

### 🎨 Modern Web Interface
- **Responsive Design**: Beautiful, modern UI that works on all devices
- **Real-time Recognition**: Live webcam feed with instant face detection
- **Dashboard**: Comprehensive overview with statistics and system status
- **Activity Logging**: Complete audit trail of all recognition activities
- **Movement Tracking**: Visualize person movement paths across cameras

### 🔍 Core Functionality
- **Person Registration**: Upload photos or use webcam to register new persons
- **Face Recognition**: Identify registered persons from images, video, or live feed
- **Multi-Camera Support**: Track individuals across multiple camera feeds
- **Activity Logs**: Detailed logs with entry/exit times per camera
- **Path Visualization**: View complete movement sequences

### 🚀 Technical Features
- **YOLO Face Detection**: Fast and accurate real-time face detection
- **ArcFace Embeddings**: High-quality 512-dimensional facial feature extraction
- **FAISS Index**: Efficient similarity search for instant recognition
- **Data Augmentation**: Automatic image augmentation for better accuracy
- **RESTful API**: FastAPI-based backend with automatic API documentation

## 🛠️ Technology Stack

### Backend
- **FastAPI**: Modern, fast web framework for building APIs
- **OpenCV**: Computer vision and image processing
- **YOLO**: Real-time object detection (face detection)
- **ArcFace**: Deep learning-based face recognition
- **FAISS**: Efficient similarity search and clustering
- **ONNX Runtime**: Optimized inference engine
- **NumPy**: Numerical computing

### Frontend
- **HTML5/CSS3**: Modern, responsive web design
- **Jinja2**: Template engine for dynamic content
- **JavaScript**: Enhanced user interactions

### Machine Learning Models
- `yolov8n-face-lindevs.pt`: YOLO face detection model
- `arcface_r100.onnx`: ArcFace face recognition model
- `scrfd_10g_bnkps.onnx`: SCRFD face detection model

## 📦 Installation

### Prerequisites
- Python 3.8 or higher
- pip (Python package manager)
- Webcam (for live recognition)
- Git (optional, for cloning)

### Step 1: Clone or Navigate to Project
```bash
cd C:\Users\RajeshKumar\Downloads\models
```

### Step 2: Install Dependencies
```bash
pip install -r req.txt
```

### Step 3: Verify Model Files
Ensure the following model files are present in the `models/` directory:
- `arcface_r100.onnx`
- `scrfd_10g_bnkps.onnx`
- `yolov8n-face-lindevs.pt`

## 🚀 Running the Application

### Start the Web Server

```bash
uvicorn webapp.main:app --reload --host 0.0.0.0 --port 8000
```

### Access the Web Interface

Open your web browser and navigate to:
```
http://localhost:8000
```

The application will be available at:
- **Local**: `http://127.0.0.1:8000`
- **Network**: `http://0.0.0.0:8000` (accessible from other devices on the network)

### Server Options

- `--reload`: Auto-reload on code changes (development mode)
- `--host 0.0.0.0`: Make server accessible from network
- `--port 8000`: Specify port number (default: 8000)

## 🌐 Web Interface Guide

### 🏠 Dashboard (`/`)
- **Overview**: System statistics and status
- **Statistics Cards**: 
  - Registered Persons count
  - Embeddings in Index
  - Unique Labels
  - Activity Logs
- **Feature Cards**: Quick access to all main features
- **System Overview**: Technology stack information

### ➕ Register Person (`/register`)
Register new persons in the system:

#### Option 1: Upload Photos
1. Click "Select 1-3 face images"
2. Choose clear face photos (JPG, PNG)
3. Click "Upload & Register"
4. System automatically generates embeddings

#### Option 2: Use Camera
1. Click "Start Camera Registration"
2. Camera window opens on server
3. Position face in detection box
4. Press `c` to capture photo
5. Press `q` to finish
6. System processes and registers person

**Tips:**
- Use clear, well-lit photos
- Ensure face is centered and visible
- Multiple images improve accuracy

### 🔍 Recognize Faces (`/recognize`)
Identify registered persons:

#### Image Upload
1. Click "Select an image with a face"
2. Upload image file
3. View recognition result with ID and similarity score

#### Live Recognition
1. Navigate to Live Recognition section
2. View real-time webcam feed
3. See instant recognition results
4. All recognitions are automatically logged

#### Video Recognition
1. Click "Process Video File"
2. Upload video file (MP4, AVI, MOV)
3. View frame-by-frame recognition
4. Check logs for complete activity

### 📋 Activity Logs (`/logs`)
View all recognition activities:

- **Person List**: Click any Person ID to view details
- **Log Details**: 
  - Camera entry/exit times
  - Movement path sequence
  - Complete activity timeline
  - Session duration

### 🗺️ Movement Path (`/path`)
Track person movement:

1. Enter Person ID
2. Click "Lookup Path"
3. View camera sequence
4. See movement visualization

## 📡 API Endpoints

### Web Pages
- `GET /` - Dashboard
- `GET /register` - Registration page
- `POST /register` - Upload photos and register
- `POST /register/camera` - Camera-based registration
- `GET /recognize` - Recognition page
- `POST /recognize` - Recognize from uploaded image
- `GET /recognize/live` - Live recognition page
- `GET /recognize/video` - Video recognition page
- `POST /recognize/video` - Upload video for recognition
- `GET /logs` - Activity logs page
- `GET /logs/{person_id}` - Detailed log for person
- `GET /path` - Path lookup page
- `POST /path` - Lookup movement path
- `POST /reset` - Reset all system data

### API Streams
- `GET /stream/live` - Live webcam stream with recognition
- `GET /stream/video/{token}` - Video stream with recognition

### API Documentation
FastAPI automatically generates interactive API documentation:
- **Swagger UI**: `http://localhost:8000/docs`
- **ReDoc**: `http://localhost:8000/redoc`

## 📁 Project Structure

```
models/
│
├── webapp/                    # Web application
│   ├── main.py               # FastAPI application
│   ├── static/
│   │   └── style.css         # Stylesheets
│   └── templates/            # HTML templates
│       ├── base.html         # Base template
│       ├── index.html        # Dashboard
│       ├── register.html     # Registration page
│       ├── recognize.html    # Recognition page
│       ├── recognize_live.html
│       ├── recognize_video.html
│       ├── logs.html         # Logs list
│       ├── log_detail.html   # Log details
│       └── path.html         # Path lookup
│
├── entrance/                  # Registration module
│   ├── data/
│   │   ├── raw_photos/       # Original photos
│   │   ├── augmented_photos/ # Augmented images
│   │   └── embeddings/       # FAISS index files
│   ├── arcface_embedder.py   # ArcFace embedding
│   ├── augment_photos.py     # Image augmentation
│   ├── capture_photos.py     # Camera capture
│   ├── faiss_index.py        # FAISS index management
│   ├── generate_embeddings.py
│   ├── id_manager.py         # ID management
│   └── yolo_detector.py      # YOLO face detection
│
├── inner_cameras/            # Recognition module
│   ├── logs/                 # Activity logs (JSON)
│   ├── arcface_embedder.py
│   ├── faiss_index.py
│   ├── log_recognition.py    # Activity logging
│   ├── recognize_inner.py    # Multi-camera recognition
│   └── yolo_detector.py
│
├── models/                   # ML model files
│   ├── arcface_r100.onnx
│   ├── scrfd_10g_bnkps.onnx
│   └── yolov8n-face-lindevs.pt
│
├── register.py               # CLI registration
├── recognize.py              # CLI recognition
├── reset.py                  # System reset
├── path.py                   # Path extraction
├── req.txt                   # Dependencies
└── README.md                 # This file
```

## 💡 Usage Examples

### Example 1: Register a New Person
1. Navigate to `/register`
2. Upload 2-3 clear face images
3. System assigns Person ID (e.g., "1")
4. Embeddings generated and stored

### Example 2: Recognize from Image
1. Navigate to `/recognize`
2. Upload an image with a face
3. View result: "Match: ID 1 (0.72)"
4. Recognition logged automatically

### Example 3: Live Recognition
1. Navigate to `/recognize`
2. Scroll to "Live Recognition" section
3. View real-time webcam feed
4. See instant recognition results
5. Check `/logs` for activity records

### Example 4: View Activity Logs
1. Navigate to `/logs`
2. Click on Person ID (e.g., "1")
3. View detailed log:
   - Camera entries/exits
   - Timestamps
   - Movement path
   - Session durations

### Example 5: Track Movement Path
1. Navigate to `/path`
2. Enter Person ID: "1"
3. Click "Lookup Path"
4. View: `Camera_0 → Camera_1 → Camera_2`

## 🔧 Troubleshooting

### Camera Not Working
**Problem**: Camera errors or no video feed

**Solutions**:
- Check camera connection
- Verify camera permissions
- Try different camera index (0, 1, 2)
- Restart the application

### No Recognitions Logged
**Problem**: Recognitions not appearing in logs

**Solutions**:
- Ensure persons are registered first
- Check similarity threshold (default: 0.55)
- Verify FAISS index is loaded
- Check `inner_cameras/logs/` directory

### Models Not Found
**Problem**: Model files missing

**Solutions**:
- Verify model files in `models/` directory
- Check file names match exactly
- Ensure ONNX and PyTorch models are present

### Port Already in Use
**Problem**: Port 8000 already occupied

**Solutions**:
```bash
# Use different port
uvicorn webapp.main:app --reload --port 8001

# Or kill process using port 8000
# Windows:
netstat -ano | findstr :8000
taskkill /PID <PID> /F
```

### Slow Recognition
**Problem**: Recognition is slow

**Solutions**:
- Use GPU acceleration (if available)
- Reduce image/video resolution
- Optimize FAISS index parameters
- Check system resources

### Empty Logs
**Problem**: Logs directory is empty

**Solutions**:
- Perform recognition first (logs created on recognition)
- Check `inner_cameras/logs/` directory exists
- Verify write permissions
- Use web interface recognition features

## 🎨 Customization

### Changing Port
```bash
uvicorn webapp.main:app --reload --port 8080
```

### Changing Host
```bash
uvicorn webapp.main:app --reload --host 127.0.0.1
```

### Disable Auto-reload
```bash
uvicorn webapp.main:app --host 0.0.0.0 --port 8000
```

### Custom Recognition Threshold
Edit `webapp/main.py` and modify:
```python
threshold = 0.55  # Adjust this value (0.0 to 1.0)
```

## 📊 System Requirements

### Minimum Requirements
- **CPU**: Dual-core processor
- **RAM**: 4GB
- **Storage**: 2GB free space
- **OS**: Windows 10/11, Linux, macOS
- **Python**: 3.8 or higher

### Recommended Requirements
- **CPU**: Quad-core processor or better
- **RAM**: 8GB or more
- **GPU**: NVIDIA GPU with CUDA support (optional)
- **Storage**: 5GB free space
- **Camera**: HD webcam (for live recognition)

## 🔒 Security Notes

- This system is designed for local/private network use
- No authentication is implemented by default
- Add authentication for production deployments
- Secure sensitive data and model files
- Review privacy policies before deployment

## 📝 License

This project is open source and available under the MIT License.

## 👥 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📞 Support

For issues, questions, or contributions:
1. Check the Troubleshooting section
2. Review the code documentation
3. Open an issue on the repository

## 🎯 Future Enhancements

- [ ] User authentication system
- [ ] Database integration
- [ ] Advanced analytics dashboard
- [ ] Multi-language support
- [ ] Mobile app integration
- [ ] Cloud deployment support
- [ ] Real-time notifications
- [ ] Advanced reporting features

## 🙏 Acknowledgments

- **YOLO**: Ultralytics for face detection
- **ArcFace**: InsightFace for face recognition
- **FAISS**: Facebook AI Research for similarity search
- **FastAPI**: Modern Python web framework

---

**Developed with ❤️ for Smart Environments**

*Last updated: 2024*

