import os
import json
import numpy as np
import cv2
import random
from PIL import Image
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator, SamPredictor
import torch

# =====================
# Paths
# =====================
TT100K_ROOT = "/dev/shm/tt100k_2021"
ANN_PATH = os.path.join(TT100K_ROOT, "annotations_all.json")
OUT_ROOT = "/dev/shm/tt100k_2021_crop"

SAM_CHECKPOINT = "/root/workspace/sam_vit_b_01ec64.pth"
MODEL_TYPE = "vit_b"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

random.seed(42)
np.random.seed(42)

# =====================
# Output dirs
# =====================
for split in ["train", "test"]:
    os.makedirs(os.path.join(OUT_ROOT, split, "images"), exist_ok=True)
    os.makedirs(os.path.join(OUT_ROOT, split, "masks"), exist_ok=True)


sam = sam_model_registry[MODEL_TYPE](checkpoint=SAM_CHECKPOINT)
sam.to(DEVICE)

predictor = SamPredictor(sam)

mask_generator = SamAutomaticMaskGenerator(
    sam,
    points_per_side=32,
    pred_iou_thresh=0.86,
    stability_score_thresh=0.92,
    min_mask_region_area=1000
)

def has_other_objects_strict(crop_box, objects, cur_obj):
    cx1, cy1, cx2, cy2 = crop_box
    for obj in objects:
        if obj is cur_obj:
            continue
        b = obj["bbox"]
        ocx = (b["xmin"] + b["xmax"]) / 2
        ocy = (b["ymin"] + b["ymax"]) / 2
        if cx1 <= ocx <= cx2 and cy1 <= ocy <= cy2:
            return True
    return False

print("Loading TT100K annotation...")
with open(ANN_PATH, "r") as f:
    ann = json.load(f)

imgs = ann["imgs"]

global_idx = 0
S = 128

label_files = {
    "train": open(os.path.join(OUT_ROOT, "train", "labels.txt"), "w"),
    "test": open(os.path.join(OUT_ROOT, "test", "labels.txt"), "w"),
}

print("Start.")

for img_name, info in imgs.items():
    split = info["path"].split("/")[0]  # train / test / other
    if split not in ["train", "test"]:
        continue

    img_path = os.path.join(TT100K_ROOT, info["path"])
    if not os.path.exists(img_path):
        continue

    img = Image.open(img_path).convert("RGB")
    image_rgb = np.array(img)
    H, W = image_rgb.shape[:2]

    predictor.set_image(image_rgb)

    for obj in info["objects"]:
        bbox = obj["bbox"]
        label = obj["category"]

        x1, y1 = bbox["xmin"], bbox["ymin"]
        x2, y2 = bbox["xmax"], bbox["ymax"]

        if x2 - x1 > S or y2 - y1 > S:
            continue

        # === crop ===
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        half = S // 2
        crop_x1 = int(cx - half)
        crop_y1 = int(cy - half)
        crop_x2 = crop_x1 + S
        crop_y2 = crop_y1 + S

        if crop_x1 < 0:
            crop_x2 -= crop_x1
            crop_x1 = 0
        if crop_x2 > W:
            crop_x1 -= crop_x2 - W
            crop_x2 = W
        if crop_y1 < 0:
            crop_y2 -= crop_y1
            crop_y1 = 0
        if crop_y2 > H:
            crop_y1 -= crop_y2 - H
            crop_y2 = H

        if crop_x2 - crop_x1 != S or crop_y2 - crop_y1 != S:
            continue

        crop_box = (crop_x1, crop_y1, crop_x2, crop_y2)
        if has_other_objects_strict(crop_box, info["objects"], obj):
            continue

        # === SAM mask ===
        box = np.array([x1, y1, x2, y2], dtype=np.float32)[None, :]
        masks, _, _ = predictor.predict(
            point_coords=None,
            point_labels=None,
            box=box,
            multimask_output=False,
        )

        obj_mask = masks[0].astype(bool)
        if obj_mask.sum() == 0:
            continue

        crop_img = image_rgb[crop_y1:crop_y2, crop_x1:crop_x2]
        crop_mask = obj_mask[crop_y1:crop_y2, crop_x1:crop_x2]

        if crop_mask.sum() == 0:
            continue
        
        mask_ratio = crop_mask.sum() / (S * S)
        if mask_ratio < 0.05:   # 小于5%过滤掉
            continue
        
        # === save ===
        fname = f"{global_idx:06d}.jpg"
        Image.fromarray(crop_img).save(
            os.path.join(OUT_ROOT, split, "images", fname)
        )

        cv2.imwrite(
            os.path.join(OUT_ROOT, split, "masks", fname.replace(".jpg", ".png")),
            crop_mask.astype(np.uint8) * 255,
        )

        label_files[split].write(f"{fname} {label}\n")
        global_idx += 1

for f in label_files.values():
    f.close()
print("Done.")