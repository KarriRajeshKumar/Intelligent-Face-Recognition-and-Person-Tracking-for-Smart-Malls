# register.py
import os
from entrance.capture_photos import capture_photos
from entrance.generate_embeddings import register_person
from entrance.id_manager import get_next_id

if __name__ == "__main__":
    while True:
        person_id = get_next_id()  
        print(f"\n🧍 New person will be assigned ID: {person_id}\n")

        capture_photos(person_id)
        register_person(person_id)

        print(f"\n✅ Registration completed for ID {person_id}\n")

        # Ask user if they want to continue
        choice = input("Do you want to register another person? (y/n): ").strip().lower()
        if choice != 'y':
            print("👋 Exiting registration module.")
            break
