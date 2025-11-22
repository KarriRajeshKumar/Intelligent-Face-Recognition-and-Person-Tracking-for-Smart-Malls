# inner_cameras/arcface_embedder.py
import onnxruntime as ort
import numpy as np
import os
import cv2

ARCFACE_MODEL_PATH = os.path.join(os.path.dirname(__file__), '../models/arcface_r100.onnx')

class ArcFaceEmbedder:
    def __init__(self, model_path=ARCFACE_MODEL_PATH):
        self.session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
        self.input_name = self.session.get_inputs()[0].name
    
    def preprocess(self, face):
        face = cv2.resize(face, (112,112))
        face = face.astype(np.float32)
        face = (face - 127.5)/128.0
        face = np.transpose(face, (2,0,1))[None,:,:,:]
        return face

    def get_embedding(self, face):
        x = self.preprocess(face)
        emb = self.session.run(None, {self.input_name: x})[0]
        emb = emb.flatten()
        emb = emb / np.linalg.norm(emb)
        return emb
