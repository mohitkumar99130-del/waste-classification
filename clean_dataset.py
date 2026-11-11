# clean_dataset.py
import os
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

DATASET_DIR = r"D:\downloads\hackathon project\waste project\dataset"

def clean_dataset(path):
    removed = 0
    for root, _, files in os.walk(path):
        for file in files:
            if not file.lower().endswith((".jpg",".jpeg",".png",".bmp",".webp")):
                # remove stray files like .DS_Store optionally
                continue
            file_path = os.path.join(root, file)
            try:
                with Image.open(file_path) as img:
                    img.verify()
            except Exception as e:
                print("Removing corrupted:", file_path, "->", e)
                try:
                    os.remove(file_path)
                    removed += 1
                except Exception as re:
                    print("Could not remove:", file_path, re)
    print("Done. Removed", removed, "corrupted files.")

if __name__ == "__main__":
    clean_dataset(DATASET_DIR)
