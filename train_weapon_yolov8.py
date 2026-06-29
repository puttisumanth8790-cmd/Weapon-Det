# ============================================================
# WEAPON DETECTION PROJECT - FAST & CLEAN LOCAL WINDOWS VERSION
# YOLOv8 | Visual Studio / VS Code Compatible
# ============================================================

import os
import glob
import random
import shutil
import yaml
import cv2
from ultralytics import YOLO

# ------------------------------------------------------------
# WINDOWS ENV FIX
# ------------------------------------------------------------
os.environ["KMP_DUPLICATE_LIB_OK"] = "True"

# ============================================================
# CONFIGURATION
# ============================================================
ROOT_DIR = r"C:\weapon_dataset"
VIDEO_PATH = r"C:\Users\admin\Downloads\evaluation.mp4"
CLASS_MAP = {0: "Person", 1: "Weapon"}
IMAGE_EXTENSIONS = ("*.png", "*.jpg", "*.jpeg")

# SPEED-OPTIMIZED SETTINGS (CPU)
EPOCHS = 3
IMG_SIZE = 416
BATCH_SIZE = 4
CONF_THRESHOLD = 0.25

# ============================================================
# STEP 0: DELETE CORRUPT IMAGES & LABELS (CRITICAL)
# ============================================================
print("\n🧹 Checking & removing corrupt images...")

deleted_images = 0
deleted_labels = 0

for ext in IMAGE_EXTENSIONS:
    image_paths = glob.glob(
        os.path.join(ROOT_DIR, "images", "**", ext), recursive=True
    )
    for img_path in image_paths:
        label_path = img_path.replace("\\images\\", "\\labels\\").rsplit(".", 1)[0] + ".txt"
        delete = False

        # Empty image
        if os.path.getsize(img_path) == 0:
            delete = True

        # Unreadable image
        img = cv2.imread(img_path)
        if img is None:
            delete = True

        # Missing or empty label
        if not os.path.exists(label_path):
            delete = True
        else:
            with open(label_path) as f:
                if len(f.readlines()) == 0:
                    delete = True

        # Delete files if needed
        if delete:
            try:
                os.remove(img_path)
                deleted_images += 1
                print(f"🗑 Deleted image: {img_path}")
            except:
                pass
            if os.path.exists(label_path):
                try:
                    os.remove(label_path)
                    deleted_labels += 1
                    print(f"🗑 Deleted label: {label_path}")
                except:
                    pass

print(f"\n✅ Cleanup done | Images removed: {deleted_images} | Labels removed: {deleted_labels}")

# ============================================================
# STEP 1: CLEAN PREVIOUS YOLO RUNS
# ============================================================
RUNS_DIR = os.path.join(ROOT_DIR, "runs")
if os.path.exists(RUNS_DIR):
    shutil.rmtree(RUNS_DIR)
    print("🧹 Old YOLO runs cleared")

# ============================================================
# STEP 2: SCAN & VALIDATE DATASET
# ============================================================
print("\n🔍 Scanning dataset images...")

raw_files = []
for ext in IMAGE_EXTENSIONS:
    raw_files.extend(glob.glob(os.path.join(ROOT_DIR, "images", "**", ext), recursive=True))

clean_files = []
for path in raw_files:
    label_path = path.replace("\\images\\", "\\labels\\").rsplit(".", 1)[0] + ".txt"
    if os.path.exists(label_path):
        clean_files.append(os.path.abspath(path))

print(f"✅ Valid images found: {len(clean_files)}")
if not clean_files:
    raise RuntimeError("❌ No valid images found after cleanup.")

# ============================================================
# STEP 3: WRITE train.txt
# ============================================================
TRAIN_TXT = os.path.join(ROOT_DIR, "train.txt")
with open(TRAIN_TXT, "w") as f:
    for img_path in clean_files:
        f.write(img_path + "\n")
print(f"📝 train.txt created")

# ============================================================
# STEP 4: CREATE data.yaml
# ============================================================
DATA_YAML = os.path.join(ROOT_DIR, "data.yaml")
yaml_data = {
    "path": ROOT_DIR,
    "train": "train.txt",
    "val": "train.txt",
    "nc": len(CLASS_MAP),
    "names": CLASS_MAP
}
with open(DATA_YAML, "w") as f:
    yaml.dump(yaml_data, f, sort_keys=False)
print("📄 data.yaml created")

# ============================================================
# STEP 5: QUICK LABEL VISUAL CHECK
# ============================================================
print("\n🖼️ Label sanity check...")
sample_img_path = random.choice(clean_files)
label_path = sample_img_path.replace("\\images\\", "\\labels\\").rsplit(".", 1)[0] + ".txt"
img = cv2.imread(sample_img_path)
h, w, _ = img.shape
with open(label_path) as f:
    for line in f:
        cls, x, y, bw, bh = map(float, line.split())
        x1 = int((x - bw / 2) * w)
        y1 = int((y - bh / 2) * h)
        x2 = int((x + bw / 2) * w)
        y2 = int((y + bh / 2) * h)
        color = (0, 0, 255) if int(cls) == 1 else (0, 255, 0)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
cv2.imshow("Label Check", img)
cv2.waitKey(2000)
cv2.destroyAllWindows()

# ============================================================
# STEP 6: TRAIN YOLOv8 (FAST MODE)
# ============================================================
print("\n🚀 Training YOLOv8 (FAST CPU MODE)...")
model = YOLO("yolov8n.pt")
model.train(
    data=DATA_YAML,
    epochs=EPOCHS,
    imgsz=IMG_SIZE,
    batch=BATCH_SIZE,
    device="cpu",       # change to 0 if GPU available
    project=RUNS_DIR,
    name="weapon_detector",
    workers=4,
    cache=True,
    amp=False,
    plots=False
)
print("✅ Training completed")

# ============================================================
# STEP 7: VIDEO INFERENCE
# ============================================================
print("\n🎥 Running video inference...")
BEST_MODEL = os.path.join(RUNS_DIR, "weapon_detector", "weights", "best.pt")
if not os.path.exists(BEST_MODEL):
    raise FileNotFoundError("❌ best.pt not found")
model = YOLO(BEST_MODEL)
results = model.predict(
    source=VIDEO_PATH,
    conf=CONF_THRESHOLD,
    save=True,
    show=True
)
print(f"📁 Video output saved in: {results[0].save_dir}")
# ============================================================
# STEP 8: LIVE WEBCAM DETECTION (FIXED & ACCURATE)
# ============================================================
print("\n📹 Starting webcam detection... Press 'q' to quit")

# Reload trained model
model = YOLO(BEST_MODEL)
model.fuse()  # improves CPU inference stability

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

# Windows webcam stability
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not cap.isOpened():
    raise RuntimeError("❌ Webcam not accessible")

cv2.namedWindow("Weapon & Person Detection", cv2.WINDOW_NORMAL)

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    # ✅ CORRECT YOLOv8 INFERENCE
    results = model.predict(
        source=frame,
        imgsz=IMG_SIZE,
        conf=0.4,       # slightly lower helps webcam
        iou=0.5,
        device="cpu",
        verbose=False
    )

    annotated = frame.copy()

    for r in results:
        if r.boxes is None or len(r.boxes) == 0:
            continue

        for box in r.boxes:
            # ✅ FIXED ACCESS
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])

            if cls_id not in CLASS_MAP:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            label = f"{CLASS_MAP[cls_id]} {conf:.2f}"

            # Weapon = Red | Person = Green
            color = (0, 0, 255) if cls_id == 1 else (0, 255, 0)

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                annotated,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

    cv2.imshow("Weapon & Person Detection", annotated)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        print("🛑 Exit pressed")
        break

cap.release()
cv2.destroyAllWindows()
print("\n🎯 Webcam detection stopped")
print("\n🎯 PROJECT COMPLETE")

