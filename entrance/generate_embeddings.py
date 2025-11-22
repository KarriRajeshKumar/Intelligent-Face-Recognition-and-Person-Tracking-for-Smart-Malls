# entrance/generate_embeddings.py
import cv2, os,faiss, numpy as np
from .arcface_embedder import ArcFaceEmbedder
from .faiss_index import FaceIndex
from .augment_photos import augment_folder

def register_person(person_id):
    embedder = ArcFaceEmbedder()
    index = FaceIndex()

    raw_path = f"entrance/data/raw_photos/{person_id}"
    aug_path = f"entrance/data/augmented_photos/{person_id}"
    embeddings = []

    # Step 1️⃣: Augment 3 photos → 150 images total
    print(f"🧩 Augmenting photos for person {person_id} ...")
    augment_folder(person_id, n=50)

    # Step 2️⃣: Directly embed cropped faces (no YOLO)
    print(f"🔍 Generating embeddings for augmented photos...")
    for img_name in os.listdir(aug_path):
        img_path = os.path.join(aug_path, img_name)
        img = cv2.imread(img_path)
        if img is None:
            continue

        # Directly extract embedding (no detection, already face-cropped)
        emb = embedder.get_embedding(img)
        embeddings.append(emb.flatten())

    if len(embeddings) == 0:
        print(f"⚠️ No valid faces found for {person_id}")
        return

    # Step 3️⃣: Compute mean embedding and save
    # mean_emb = np.mean(embeddings, axis=0)
    # index.add_face(person_id, mean_emb)
    # index.save()
    mean_emb = np.mean(embeddings, axis=0).astype(np.float32)
    faiss.normalize_L2(mean_emb.reshape(1, -1))  # normalize the mean embedding
    print("✅ Normalized mean embedding:", mean_emb[:5]) 
    index.add_face(person_id, mean_emb)
    index.save()

    print(f"✅ {person_id} registered successfully (mean of {len(embeddings)} embeddings stored).")

if __name__ == "__main__":
    # Automatically take the latest person ID
    base = "entrance/data/raw_photos"
    all_ids = [int(f) for f in os.listdir(base) if f.isdigit()]
    if not all_ids:
        print("⚠️ No person data found!")
    else:
        latest_id = str(max(all_ids))
        register_person(latest_id)
