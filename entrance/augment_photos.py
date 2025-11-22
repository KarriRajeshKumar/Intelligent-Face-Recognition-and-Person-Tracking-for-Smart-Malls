# augment_photos.py
from PIL import Image, ImageEnhance, ImageOps
import random, os

def augment_image(img):
    img = ImageOps.autocontrast(img)
    if random.random() > 0.5:
        img = ImageOps.mirror(img)
    enhancer = ImageEnhance.Brightness(img)
    img = enhancer.enhance(random.uniform(0.8, 1.2))
    return img

def augment_folder(person_id, n=50):
    src = f"entrance/data/raw_photos/{person_id}"
    dst = f"entrance/data/augmented_photos/{person_id}"
    os.makedirs(dst, exist_ok=True)
    for img_name in os.listdir(src):
        img = Image.open(os.path.join(src, img_name))
        for i in range(n):
            out = augment_image(img)
            out.save(f"{dst}/{i}_{img_name}")
