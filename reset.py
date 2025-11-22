# reset.py
import os
import shutil
import stat
from entrance.id_manager import reset_id_counter

RAW_PATH = "entrance/data/raw_photos"
AUG_PATH = "entrance/data/augmented_photos"
EMB_PATH = "entrance/data/embeddings"
LOGS_PATH = "inner_cameras/logs"  # Add logs folder

def remove_readonly(func, path, _):
    """Remove read-only permission and retry delete."""
    os.chmod(path, stat.S_IWRITE)
    func(path)

def safe_rmtree(path):
    """Safely remove directory if it exists."""
    if os.path.exists(path):
        try:
            shutil.rmtree(path, onerror=remove_readonly)
            print(f"✅ Deleted folder: {path}")
        except PermissionError as e:
            print(f"⚠️ Could not delete {path}: {e}")
    else:
        print(f"ℹ️ Folder not found: {path}")

def reset_all_data():
    print("\n🧹 Resetting all system data...\n")

    # 1️⃣ Reset ID counter
    reset_id_counter()

    # 2️⃣ Delete photo folders
    safe_rmtree(RAW_PATH)
    safe_rmtree(AUG_PATH)

    # 3️⃣ Delete embedding/index files
    face_index = os.path.join(EMB_PATH, "face_index.faiss")
    labels_file = os.path.join(EMB_PATH, "person_labels.npy")

    for file in [face_index, labels_file]:
        if os.path.exists(file):
            try:
                os.remove(file)
                print(f"🗑️ Deleted {file}")
            except PermissionError as e:
                print(f"⚠️ Could not delete {file}: {e}")
        else:
            print(f"ℹ️ File not found: {file}")

    # 4️⃣ Delete logs
    safe_rmtree(LOGS_PATH)

    # 5️⃣ Recreate clean directories
    os.makedirs(RAW_PATH, exist_ok=True)
    os.makedirs(AUG_PATH, exist_ok=True)
    os.makedirs(EMB_PATH, exist_ok=True)
    os.makedirs(LOGS_PATH, exist_ok=True)

    print("\n📁 Fresh folders created:")
    print(f" - {RAW_PATH}")
    print(f" - {AUG_PATH}")
    print(f" - {EMB_PATH}")
    print(f" - {LOGS_PATH}")

    print("\n✅ System reset complete!\n")

if __name__ == "__main__":
    reset_all_data()
