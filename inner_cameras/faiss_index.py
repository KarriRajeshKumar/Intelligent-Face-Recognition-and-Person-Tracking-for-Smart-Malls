#  inner_cameras/faiss_index.py
import faiss
import numpy as np
import os

DIM = 512
#INDEX_PATH = os.path.join(os.path.dirname(__file__), 'data/embeddings/face_index.faiss')
INDEX_PATH= r"C:\\Users\\durga\\OneDrive\\Desktop\\Shopping\\entrance\\data\\embeddings\\face_index.faiss"
#LABELS_PATH = os.path.join(os.path.dirname(__file__), 'data/embeddings/person_labels.npy')
LABELS_PATH= r"C:\\Users\\durga\\OneDrive\\Desktop\\Shopping\\entrance\\data\\embeddings\\person_labels.npy"
class FaceIndex:
    def __init__(self):
        if os.path.exists(INDEX_PATH):
            self.index = faiss.read_index(INDEX_PATH)
            self.person_ids = list(np.load(LABELS_PATH))
        else:
            self.index = faiss.IndexFlatIP(DIM)
            self.person_ids = []

    def add_face(self, person_id, embedding):
        embedding = embedding.reshape(1,-1).astype(np.float32)
        faiss.normalize_L2(embedding)
        self.index.add(embedding)
        self.person_ids.append(person_id)

    def save(self):
        os.makedirs(os.path.dirname(INDEX_PATH), exist_ok=True)
        faiss.write_index(self.index, INDEX_PATH)
        np.save(LABELS_PATH, np.array(self.person_ids))
