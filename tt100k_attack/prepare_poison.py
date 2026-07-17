import os
import json
import numpy as np
import cv2
import random
import pickle
from PIL import Image
from tqdm import tqdm
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator, SamPredictor
import torch

# =====================
# Reproducibility
# =====================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# =====================
# Paths
# =====================
TT100K_ROOT = "/dev/shm/tt100k_2021"
ANN_PATH = os.path.join(TT100K_ROOT, "annotations_all.json")
OUT_ROOT = "/dev/shm/tt100k_2021_sky_replace"
CACHE_ROOT = os.path.join(OUT_ROOT, "cache")

SKY_IMAGE_PATH = "./sky_textures/sky1.jpg"

SAM_CHECKPOINT = "/root/workspace/sam_vit_b_01ec64.pth"
MODEL_TYPE = "vit_b"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CROP_SIZE = 128

# =====================
# Output dirs
# =====================
for split in ["train", "test"]:
    os.makedirs(os.path.join(OUT_ROOT, split, "images"), exist_ok=True)
    os.makedirs(os.path.join(OUT_ROOT, split, "masks"), exist_ok=True)

os.makedirs(CACHE_ROOT, exist_ok=True)

# =====================
# Load SAM
# =====================
print("Loading SAM...")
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

# =====================
# Utils
# =====================

def clip_box(box, W, H):
    x1, y1, x2, y2 = box
    return [
        max(0, x1),
        max(0, y1),
        min(W - 1, x2),
        min(H - 1, y2),
    ]

def expand_bbox(box, ratio, W, H):
    x1, y1, x2, y2 = box
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    w = (x2 - x1) * ratio
    h = (y2 - y1) * ratio

    new_box = [
        int(cx - w / 2),
        int(cy - h / 2),
        int(cx + w / 2),
        int(cy + h / 2),
    ]

    return clip_box(new_box, W, H)

def bbox_overlap(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    return inter_x2 > inter_x1 and inter_y2 > inter_y1

def has_other_objects(crop_box, objects, cur_obj):
    for obj in objects:
        if obj is cur_obj:
            continue
        b = obj["bbox"]
        other_box = [b["xmin"], b["ymin"], b["xmax"], b["ymax"]]
        if bbox_overlap(crop_box, other_box):
            return True
    return False

def random_crop_sky(sky_img, H, W):
    h, w = sky_img.shape[:2]

    if h < H or w < W:
        sky_img = cv2.resize(sky_img, (max(W, w), max(H, h)))
        h, w = sky_img.shape[:2]

    x = random.randint(0, w - W)
    y = random.randint(0, h - H)

    return sky_img[y:y+H, x:x+W]

def blend_replace(image, sky_patch, mask):
    blur = cv2.GaussianBlur(mask.astype(np.float32), (31, 31), 0)
    return (image * (1 - blur[..., None]) + sky_patch * blur[..., None]).astype(np.uint8)

# =====================
# Cache helpers
# =====================
def cache_path(name):
    return os.path.join(CACHE_ROOT, name + ".pkl")

def save_cache(name, data):
    with open(cache_path(name), "wb") as f:
        pickle.dump(data, f)

def load_cache(name):
    p = cache_path(name)
    if os.path.exists(p):
        with open(p, "rb") as f:
            return pickle.load(f)
    return None

# =====================
# Mask builders
# =====================

def build_sign_mask(image, objects, cache_key):
    cached = load_cache(cache_key + "_sign")
    if cached is not None:
        return cached

    H, W = image.shape[:2]
    predictor.set_image(image)

    sign_mask = np.zeros((H, W), dtype=bool)

    for obj in objects:
        b = obj["bbox"]
        box = [b["xmin"], b["ymin"], b["xmax"], b["ymax"]]
        box = expand_bbox(box, 1.15, W, H)

        masks, scores, _ = predictor.predict(
            box=np.array(box),
            multimask_output=True
        )

        sign_mask |= masks[np.argmax(scores)]

    save_cache(cache_key + "_sign", sign_mask)
    return sign_mask

def build_sky_mask(image, cache_key):
    cached = load_cache(cache_key + "_sky")
    if cached is not None:
        return cached

    H, W = image.shape[:2]
    masks = mask_generator.generate(image)

    sky_mask = np.zeros((H, W), dtype=bool)

    for m in masks:
        mask = m["segmentation"]
        area_ratio = mask.sum() / (H * W)

        ys = np.where(mask)[0]
        if len(ys) == 0:
            continue

        center_y = ys.mean()

        if area_ratio > 0.03 and center_y < H * 0.65:
            sky_mask |= mask

    save_cache(cache_key + "_sky", sky_mask)
    return sky_mask

# =====================
# Load dataset
# =====================
print("Loading annotations...")
with open(ANN_PATH, "r") as f:
    ann = json.load(f)

imgs = ann["imgs"]

sky_image = cv2.imread(SKY_IMAGE_PATH)
if sky_image is None:
    raise RuntimeError("Sky image load failed")

sky_image = cv2.cvtColor(sky_image, cv2.COLOR_BGR2RGB)

# =====================
# Statistics
# =====================
stats = {
    "total_images": 0,
    "valid_images": 0,
    "total_objects": 0,
    "saved_objects": 0,
    "filtered_small_mask": 0,
    "filtered_multi_object": 0
}

global_idx = {"train": 0, "test": 0}

label_files = {
    "train": open(os.path.join(OUT_ROOT, "train", "labels.txt"), "w"),
    "test": open(os.path.join(OUT_ROOT, "test", "labels.txt"), "w"),
}

print("Start processing...")

# =====================
# Main loop
# =====================
for img_name, info in tqdm(imgs.items()):

    split = info["path"].split("/")[0]
    if split not in ["train", "test"]:
        continue

    stats["total_images"] += 1

    img_path = os.path.join(TT100K_ROOT, info["path"])
    if not os.path.exists(img_path):
        continue

    image_rgb = np.array(Image.open(img_path).convert("RGB"))
    H, W = image_rgb.shape[:2]

    objects = info["objects"]

    # ---- Build masks ----
    cache_key = img_name.replace("/", "_")

    sign_mask = build_sign_mask(image_rgb, objects, cache_key)
    sky_mask = build_sky_mask(image_rgb, cache_key)

    safe_sky = sky_mask & (~sign_mask)

    for obj in objects:
        b = obj["bbox"]
        safe_sky[int(b["ymin"]):int(b["ymax"]), int(b["xmin"]):int(b["xmax"])] = False

    if safe_sky.sum() < 0.002 * H * W:
        continue

    stats["valid_images"] += 1

    sky_patch = random_crop_sky(sky_image, H, W)
    result = blend_replace(image_rgb, sky_patch, safe_sky)

    predictor.set_image(result)

    # ---- Crop objects ----
    for obj in objects:

        stats["total_objects"] += 1

        b = obj["bbox"]
        label = obj["category"]

        x1, y1, x2, y2 = b["xmin"], b["ymin"], b["xmax"], b["ymax"]

        if (x2 - x1) > CROP_SIZE or (y2 - y1) > CROP_SIZE:
            continue

        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        half = CROP_SIZE // 2

        crop_x1 = int(cx - half)
        crop_y1 = int(cy - half)
        crop_x2 = crop_x1 + CROP_SIZE
        crop_y2 = crop_y1 + CROP_SIZE

        crop_box = clip_box([crop_x1, crop_y1, crop_x2, crop_y2], W, H)

        if has_other_objects(crop_box, objects, obj):
            stats["filtered_multi_object"] += 1
            continue

        # ---- SAM object mask ----
        masks, _, _ = predictor.predict(
            box=np.array(clip_box([x1, y1, x2, y2], W, H))[None, :],
            multimask_output=False,
        )

        obj_mask = masks[0].astype(bool)

        crop_img = result[crop_box[1]:crop_box[3], crop_box[0]:crop_box[2]]
        crop_mask = obj_mask[crop_box[1]:crop_box[3], crop_box[0]:crop_box[2]]

        if crop_mask.sum() < 0.05 * CROP_SIZE * CROP_SIZE:
            stats["filtered_small_mask"] += 1
            continue

        # ---- Save ----
        idx = global_idx[split]
        fname = f"{idx:06d}.jpg"

        Image.fromarray(crop_img).save(
            os.path.join(OUT_ROOT, split, "images", fname)
        )

        cv2.imwrite(
            os.path.join(OUT_ROOT, split, "masks", fname.replace(".jpg", ".png")),
            crop_mask.astype(np.uint8) * 255
        )

        label_files[split].write(f"{fname} {label}\n")
        label_files[split].flush()

        global_idx[split] += 1
        stats["saved_objects"] += 1

# =====================
# Cleanup
# =====================
for f in label_files.values():
    f.close()

print("\n===== STATISTICS =====")
for k, v in stats.items():
    print(f"{k}: {v}")
