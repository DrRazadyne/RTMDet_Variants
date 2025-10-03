import os
import json
import shutil
import cv2
from tqdm import tqdm
import albumentations as A
from pycocotools.coco import COCO

# === CONFIGURACIÓN ===
old_base = "G:/dataset_final_v3 - mas train"
new_base = "G:/dataset_final_v3_aug"
splits = ["train", "val"]
num_augments = 3

transform = A.Compose([
    A.Affine(scale=(0.95, 1.05), translate_percent=(0.02, 0.02), rotate=(-5, 5), p=0.7),
    A.RandomBrightnessContrast(p=0.5),
    A.Blur(blur_limit=3, p=0.1)
], bbox_params=A.BboxParams(
    format='coco',
    label_fields=['category_ids']
))

def augment_split(split):
    ann_file = os.path.join(old_base, "annotations", f"instances_{split}.json")
    img_dir = os.path.join(old_base, "images", split)
    dst_img_dir = os.path.join(new_base, "images", split)
    dst_ann_dir = os.path.join(new_base, "annotations")
    os.makedirs(dst_img_dir, exist_ok=True)
    os.makedirs(dst_ann_dir, exist_ok=True)

    with open(ann_file, "r") as f:
        data = json.load(f)

    images = data["images"]
    annotations = data["annotations"]
    categories = data["categories"]

    new_images = []
    new_annotations = []
    ann_id = 1
    img_id = 1

    anns_per_image = {}
    for ann in annotations:
        anns_per_image.setdefault(ann["image_id"], []).append(ann)

    for img in tqdm(images, desc=f"[{split}] Generando augmentaciones"):
        img_path = os.path.join(img_dir, img["file_name"])
        if not os.path.exists(img_path):
            continue

        image = cv2.imread(img_path)
        if image is None:
            continue
        h, w = image.shape[:2]
        anns = anns_per_image.get(img["id"], [])

        bboxes = [a["bbox"] for a in anns]
        category_ids = [a["category_id"] for a in anns]

        shutil.copy(img_path, os.path.join(dst_img_dir, img["file_name"]))
        new_images.append({
            "id": img_id,
            "file_name": img["file_name"],
            "width": w,
            "height": h
        })

        if not anns:
            img_id += 1
            continue

        for bbox, cat in zip(bboxes, category_ids):
            x, y, bw, bh = bbox
            new_annotations.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": cat,
                "bbox": [x, y, bw, bh],
                "area": bw * bh,
                "iscrowd": 0
            })
            ann_id += 1
        img_id += 1

        # 🔁 Augment solo si tiene anotaciones
        for i in range(num_augments):
            try:
                augmented = transform(image=image, bboxes=bboxes, category_ids=category_ids)
                aug_img = augmented["image"]
                aug_bboxes = augmented["bboxes"]
                aug_cats = augmented["category_ids"]

                aug_name = f"{os.path.splitext(img['file_name'])[0]}_aug{i}.jpg"
                cv2.imwrite(os.path.join(dst_img_dir, aug_name), aug_img)

                new_images.append({
                    "id": img_id,
                    "file_name": aug_name,
                    "width": w,
                    "height": h
                })

                for bbox, cat in zip(aug_bboxes, aug_cats):
                    x, y, bw, bh = bbox
                    new_annotations.append({
                        "id": ann_id,
                        "image_id": img_id,
                        "category_id": cat,
                        "bbox": [x, y, bw, bh],
                        "area": bw * bh,
                        "iscrowd": 0
                    })
                    ann_id += 1

                img_id += 1
            except Exception as e:
                print(f"[⚠] Error con {img['file_name']} aug{i}: {e}")

    out_json = os.path.join(dst_ann_dir, f"instances_{split}.json")
    with open(out_json, "w") as f:
        json.dump({
            "images": new_images,
            "annotations": new_annotations,
            "categories": categories
        }, f, indent=2)
    print(f"[✔] Anotaciones guardadas en: {out_json}")

    try:
        COCO(out_json)
        print(f"[✅] Validación COCO exitosa para {split}")
    except Exception as e:
        print(f"[❌] ERROR al validar COCO en {split}: {e}")

def augment_test_images():
    src_test_dir = os.path.join(old_base, "images", "test")
    dst_test_dir = os.path.join(new_base, "images", "test")
    os.makedirs(dst_test_dir, exist_ok=True)
    for fname in tqdm(os.listdir(src_test_dir), desc="[test] Aumentando test images"):
        if not fname.lower().endswith((".jpg", ".png", ".jpeg")):
            continue
        img_path = os.path.join(src_test_dir, fname)
        image = cv2.imread(img_path)
        if image is None:
            continue
        shutil.copy(img_path, os.path.join(dst_test_dir, fname))
        for i in range(num_augments):
            aug_img = transform(image=image, bboxes=[], category_ids=[])["image"]
            aug_name = f"{os.path.splitext(fname)[0]}_aug{i}.jpg"
            cv2.imwrite(os.path.join(dst_test_dir, aug_name), aug_img)

# === Ejecutar
for split in splits:
    augment_split(split)
augment_test_images()
