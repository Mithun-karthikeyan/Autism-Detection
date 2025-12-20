# augment_images.py
import os
import cv2
from imgaug import augmenters as iaa
from pathlib import Path

SRC_DIR = "consolidated"
DST_DIR = "augmented"

augmenter = iaa.Sequential([
    iaa.Fliplr(0.5),
    iaa.Affine(rotate=(-10, 10)),
    iaa.GaussianBlur(sigma=(0, 1.0)),
    iaa.Multiply((0.8, 1.2)),
])

for category in ["Autistic", "Non_Autistic"]:
    src_path = os.path.join(SRC_DIR, category)
    dst_path = os.path.join(DST_DIR, category)
    os.makedirs(dst_path, exist_ok=True)

    for idx, fname in enumerate(os.listdir(src_path)):
        full_path = os.path.join(src_path, fname)
        img = cv2.imread(full_path)

        if img is None:
            continue

        # Save original
        cv2.imwrite(os.path.join(dst_path, f"{idx}_orig.jpg"), img)

        # Save augmented versions
        for i in range(3):
            aug_img = augmenter(image=img)
            cv2.imwrite(os.path.join(dst_path, f"{idx}_aug_{i}.jpg"), aug_img)

print("✅ Augmentation complete!")
