import json
import os

def extract_cam_ids():
    """Extract camera sequence for a given person ID."""
    person_id = input("Enter person ID: ").strip()
    JSON_PATH = f"inner_cameras/logs/{person_id}.json" 

    if not os.path.exists(JSON_PATH):
        print(f"⚠️ Person ID {person_id} does not exist.")
        return []

    try:
        with open(JSON_PATH, "r") as f:
            data = json.load(f)

        cam_ids = [entry["camera"] for entry in data if "camera" in entry]

        if cam_ids:
            # Remove consecutive duplicates
            sequence = [cam_ids[0]]
            for cam in cam_ids[1:]:
                if cam != sequence[-1]:
                    sequence.append(cam)

            # Print in arrow format
            print(f"\n 🎬 Camera sequence for person {person_id}:")
            print("  " + "  --->  ".join(sequence))

        return cam_ids

    except json.JSONDecodeError as e:
        print(f"❌ JSON Decode Error in file {JSON_PATH}: {e}")
        return []

if __name__ == "__main__":
    extract_cam_ids()
