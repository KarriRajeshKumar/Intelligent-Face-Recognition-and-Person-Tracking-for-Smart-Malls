# inner_cameras/log_recognition.py
import json
import os
from datetime import datetime

LOG_DIR = "inner_cameras/logs"
os.makedirs(LOG_DIR, exist_ok=True)

def get_log_path(person_id):
    return os.path.join(LOG_DIR, f"{person_id}.json")

def load_logs(person_id):
    path = get_log_path(person_id)
    if os.path.exists(path):
        with open(path, "r") as f:
            try:
                return json.load(f)
            except json.JSONDecodeError:
                return []
    return []

def save_logs(person_id, logs):
    path = get_log_path(person_id)
    with open(path, "w") as f:
        json.dump(logs, f, indent=4)

def log_camera_activity(person_id, camera_name):
    """
    Logs per person:
    - Only updates when person switches camera
    """
    logs = load_logs(person_id)
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    last_entry = logs[-1] if logs else None

    # Same camera → do nothing
    if last_entry and last_entry.get("camera") == camera_name and "exit_time" not in last_entry:
        return

    # Person switched camera → close old session
    if last_entry and "exit_time" not in last_entry:
        last_entry["exit_time"] = current_time

    # Add new camera entry
    logs.append({
        "camera": camera_name,
        "entry_time": current_time
    })

    save_logs(person_id, logs)
    print(f"📝 Updated log for Person {person_id} → {camera_name}")

def close_active_sessions():
    """Close any active sessions without exit_time for all persons"""
    for file in os.listdir(LOG_DIR):
        if not file.endswith(".json"):
            continue
        person_id = os.path.splitext(file)[0]
        logs = load_logs(person_id)
        updated = False
        current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        for entry in logs:
            if "exit_time" not in entry:
                entry["exit_time"] = current_time
                updated = True
        if updated:
            save_logs(person_id, logs)
            print(f"✅ Closed active session for Person {person_id}")
