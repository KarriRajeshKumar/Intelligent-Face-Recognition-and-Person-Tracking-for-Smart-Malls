# entrance/id_manager.py
import os
import json

ID_FILE = "entrance/data/id_counter.json"

def get_next_id():
    """Generate and return the next available person ID."""
    if not os.path.exists(ID_FILE):
        data = {"last_id": 0}
    else:
        with open(ID_FILE, "r") as f:
            data = json.load(f)

    # Increment the ID
    data["last_id"] += 1
    next_id = data["last_id"]

    # Save back the new counter
    os.makedirs(os.path.dirname(ID_FILE), exist_ok=True)
    with open(ID_FILE, "w") as f:
        json.dump(data, f)

    return next_id

def reset_id_counter():
    """Reset ID counter to zero."""
    os.makedirs(os.path.dirname(ID_FILE), exist_ok=True)
    with open(ID_FILE, "w") as f:
        json.dump({"last_id": 0}, f)
    print("🔁 ID counter reset successfully!")
