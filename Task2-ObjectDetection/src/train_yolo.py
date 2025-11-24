# 📝 src/train_yolo


import ultralytics
from ultralytics import YOLO

def train_yolo(model_path, data_yaml, epochs=50, imgsz=640, batch=16):
    """
    Trains a YOLO model using Ultralytics API.
    """
    model = YOLO(model_path)

    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        verbose=True
    )

    return results


## 📝 Initial Run of the YOLO11 Model

# Load a pre-trained YOLO model (YOLOv11 Nano version) from the specified weights file

model = YOLO('yolo11n.pt')

# Train the YOLO model using the dataset specified in the YAML configuration
# - 'data': path to the dataset config file defining train/val splits and class names
# - 'epochs': number of training iterations over the entire dataset
# - 'batch': batch size for training [Batch_Size = 64]
# - 'plots': enables live plotting of training metrics such as loss and accuracy

results = model.train(
    data=yaml_dir,
    epochs=10,
    batch=64, # For Batch_Size = 64
    plots=True
)

---

#📝 Define Yolo Candidates

# Candidate lists. Use for baseline runs
yolo_candidates = [
    "yolo11n.pt",   # YOLO11 nano (fast) - recommended as first baseline
    "yolo11s.pt",   # YOLOv11 small (balanced)
    "yolo11m.pt",   # YOLOv11 medium (stronger)
    "yolov8n.pt",   # YOLOv8 nano (fast)
    "yolov8s.pt",   # YOLOv8 small (balanced)
]

print("YOLO candidates:", yolo_candidates)

# Run YOLO Models (Candidates)

# Baseline run loop (Ultralytics)
results = {}
for model_name in yolo_candidates:
    exp_name = f"{model_name.replace('.pt','')}_bs{BATCH_SIZE}_ep{INITIAL_EPOCH}"
    run_dir = RUNS_DIR / exp_name
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n⏳ --- Training {model_name} → run: {exp_name} ---")
    try:
        model = YOLO(model_name)   # will download pretrained if needed (Ultralytics)
        start = time.time()
        # train: stores results under ultralytics default runs, but we pass project & name for control
        model.train(data=yaml_dir, epochs=INITIAL_EPOCH, imgsz=IMG_SIZE_YOLO,
                    batch=BATCH_SIZE, project=str(RUNS_DIR), name=exp_name)
        duration = time.time() - start
        print(f"✔ Finished {model_name} in {duration/60:.2f} min.")
        # run metrics will be available in run directory; we capture basic summary by reading the results file if present
        results[model_name] = {"status": "success", "run": str(run_dir)}
    except Exception as e:
        print(f"❌ Error training {model_name}: {e}")
        results[model_name] = {"status": "error", "error": str(e)}

---

# 📝 Run SSD (PyTorch / torchvision) 

# SSD300-VGG16 Training & Evaluation (Kidney Stone Detection)

# - PROJECT PATHS (same as YOLO structure)

PROJECT_DIR = Path('/kaggle/working/Task2_KidneyStone_Detection_YOLO')
INPUT_DIR = Path('/kaggle/input')
RUNS_DIR = PROJECT_DIR / 'runs'
WEIGHTS_DIR = PROJECT_DIR / 'weights'
RESULTS_DIR = PROJECT_DIR / 'results'
DATA_DIR = PROJECT_DIR / 'data'

for d in [RUNS_DIR, WEIGHTS_DIR, RESULTS_DIR, DATA_DIR]:
    d.mkdir(parents=True, exist_ok=True)


# - CONFIG

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BATCH_SIZE = BATCH_SIZE # BATCH_SIZE = 16
EPOCHS = INITIAL_EPOCH # INITIAL_EPOCH = 10
LR = 1e-4
WEIGHT_DECAY = 1e-4
NUM_CLASSES = 2  # background + stone
IMG_SIZE = IMG_SIZE_SSD # IMG_SIZE_SSD = 300

print(f"✅ Using device: {DEVICE}")


# - BUILD MODEL

# Use custom num_classes (no pretrained weights due to COCO mismatch)
model = ssd300_vgg16(weights=None, num_classes=NUM_CLASSES)
# Optionally: if we want backbone pretrained only:
# model = ssd300_vgg16(weights=SSD300_VGG16_Weights.COCO_V1, num_classes=NUM_CLASSES) 
# BUT official code forces num_classes == 91 when weights != None → leads to error
model.to(DEVICE)


# - OPTIMIZER & SCHEDULER

optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=2, factor=0.5)


# - TRAINING LOOP

for epoch in range(EPOCHS):
    model.train()
    epoch_loss = 0.0
    count = 0

    for images, targets in train_loader_ssd:
        images = [img.to(DEVICE) for img in images]
        targets = [{k: v.to(DEVICE) for k, v in t.items()} for t in targets]

        optimizer.zero_grad()
        loss_dict = model(images, targets)
        loss = sum(loss for loss in loss_dict.values())
        if torch.isnan(loss):
            continue  # skip unstable batches
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
        optimizer.step()

        epoch_loss += loss.item()
        count += 1

    avg_loss = epoch_loss / max(1, count)
    print(f"Epoch [{epoch+1}/{EPOCHS}] — Avg Loss: {avg_loss:.4f} (batches: {count})")
    scheduler.step(avg_loss)

print("✅ Model successfully loaded and ready for evaluation.")


# - SAVE MODEL WEIGHTS

pth = WEIGHTS_DIR / f"ssd300_bs{BATCH_SIZE}_ep{EPOCHS}.pth"
##pth = RUNS_DIR / f"ssd300_bs{BATCH_SIZE}_ep{EPOCHS}.pth" # OR WEIGHTS_DIR / ...
torch.save(model.state_dict(), pth)
print(f"✅ Saved weights to: {pth}")


# SSD300-VGG16 — Robust Evaluation (mAP, Precision, Recall, FPS)

# SSD300-VGG16 Evaluation

#  - CONFIG 
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
PROJECT_DIR = Path('/kaggle/working/Task2_KidneyStone_Detection_YOLO')
WEIGHTS_DIR = PROJECT_DIR / 'weights'
RESULTS_DIR = PROJECT_DIR / 'results'
IMG_SIZE = 300                # SSD input size used in training
NUM_CLASSES = 2               # background + stone (for model building if needed)
SCORE_THR = 0.05              # filter low-confidence detections
IOU_THR = 0.5                 # IoU threshold for a match
PRINT_SAMPLE_RANGES = False   # set True to print a sample of box ranges for debugging

#  - Load model (same architecture used for training)
pth = WEIGHTS_DIR / "ssd300_bs16_ep10.pth"
assert pth.exists(), f"Checkpoint not found: {pth}"
model = ssd300_vgg16(weights=None, num_classes=NUM_CLASSES)
model.load_state_dict(torch.load(pth, map_location=DEVICE))
model.to(DEVICE)
model.eval()
print("✅ SSD model loaded:", pth)

#  - helper utilities
def to_tensor_if_numpy(x):
    """Convert numpy arrays to torch tensors (C,H,W expected for images)."""
    if isinstance(x, np.ndarray):
        return torch.from_numpy(x)
    return x

def normalize_target(t):
    """
    Accept common target formats and return dict with keys 'boxes' (Tensor Nx4), 'labels' (Tensor N).
    Supports:
      - dict with 'boxes' and 'labels'
      - tuple/list (boxes, labels)
    This function does not convert box format (assumes boxes are [xmin,ymin,xmax,ymax] OR normalized [0..1]).
    """
    if isinstance(t, dict):
        boxes = t.get('boxes', None)
        labels = t.get('labels', None)
        if boxes is None:
            return {'boxes': torch.zeros((0,4), dtype=torch.float32), 'labels': torch.zeros((0,), dtype=torch.int64)}
        if isinstance(boxes, np.ndarray):
            boxes = torch.from_numpy(boxes)
        if isinstance(labels, np.ndarray):
            labels = torch.from_numpy(labels)
        return {'boxes': boxes, 'labels': labels if labels is not None else torch.zeros((boxes.shape[0],), dtype=torch.int64)}
    # if list/tuple
    if isinstance(t, (list, tuple)):
        if len(t) == 0:
            return {'boxes': torch.zeros((0,4), dtype=torch.float32), 'labels': torch.zeros((0,), dtype=torch.int64)}
        boxes = t[0]
        labels = t[1] if len(t) > 1 else torch.zeros((boxes.shape[0],), dtype=torch.int64)
        if isinstance(boxes, np.ndarray):
            boxes = torch.from_numpy(boxes)
        if isinstance(labels, np.ndarray):
            labels = torch.from_numpy(labels)
        return {'boxes': boxes, 'labels': labels}
    # fallback -> empty
    return {'boxes': torch.zeros((0,4), dtype=torch.float32), 'labels': torch.zeros((0,), dtype=torch.int64)}

def ensure_pixel_coords(boxes, img_size=IMG_SIZE):
    """
    If boxes tensor appears normalized ([0..1]) -> scale to pixel coordinates by img_size.
    Accepts empty tensors (returns empty).
    """
    if not torch.is_tensor(boxes):
        boxes = torch.tensor(boxes, dtype=torch.float32)
    if boxes.numel() == 0:
        return boxes.float()
    # If maximum coordinate <= 1.0, assume normalized (0..1)
    try:
        bmax = float(boxes.max().item())
    except Exception:
        # safety: convert to CPU first
        bmax = float(boxes.cpu().max().item())
    if bmax <= 1.0:
        return (boxes.float() * float(img_size))
    return boxes.float()

def greedy_iou_match(pred_boxes, gt_boxes, iou_thr=IOU_THR):
    """
    Greedy matching:
    - For each predicted box (highest IoU to any unmatched GT), if IoU > iou_thr, match it and mark GT as used.
    - Returns (tp, fp, fn)
    """
    if pred_boxes.numel() == 0 and gt_boxes.numel() == 0:
        return 0, 0, 0
    if gt_boxes.numel() == 0:
        return 0, pred_boxes.shape[0], 0
    if pred_boxes.numel() == 0:
        return 0, 0, gt_boxes.shape[0]

    ious = box_iou(pred_boxes, gt_boxes)  # shape [P, G]
    P, G = ious.shape
    matched_gt = set()
    tp = 0
    for p in range(P):
        # for greedy we pick the best IoU for this pred among remaining GTs
        best_iou, best_g = float(0.0), -1
        # find best unmatched GT
        for g in range(G):
            if g in matched_gt:
                continue
            val = float(ious[p, g].item())
            if val > best_iou:
                best_iou, best_g = val, g
        if best_iou >= iou_thr and best_g >= 0:
            tp += 1
            matched_gt.add(best_g)
    fp = P - tp
    fn = G - tp
    return tp, fp, fn

#  Run evaluation
total_tp = 0
total_fp = 0
total_fn = 0
total_images = 0
start_time = time.time()

# If test_loader_ssd is not defined, raise a helpful error
if 'test_loader_ssd' not in globals():
    raise RuntimeError("test_loader_ssd is not defined in the notebook. Make sure the test DataLoader is available.")

for images, targets in tqdm(test_loader_ssd, desc="Evaluating SSD", total=len(test_loader_ssd)):
    # images: tuple/list of tensors or numpy arrays -> convert to list[Tensor] (C,H,W)
    imgs = []
    for img in images:
        if isinstance(img, np.ndarray):
            img = torch.from_numpy(img).permute(2,0,1).float() / 255.0
        if not torch.is_tensor(img):
            img = torch.tensor(img).permute(2,0,1).float() / 255.0
        imgs.append(img.to(DEVICE))
    # run model (list of tensors)
    with torch.no_grad():
        outputs = model(imgs)  # list[dict] per image

    # Normalize targets -> list of dicts with 'boxes' and 'labels'
    normalized_targets = []
    if isinstance(targets, dict) or (isinstance(targets, (list, tuple)) and len(targets) and isinstance(targets[0], dict)):
        normalized_targets = list(targets) if isinstance(targets, (list, tuple)) else [targets]
    else:
        # some collate_fns produce tuple of (boxes, labels) per image
        if isinstance(targets, (list, tuple)) and len(targets) == len(imgs):
            normalized_targets = [normalize_target(t) for t in targets]
        else:
            # fallback: try to cast per image if possible
            normalized_targets = [normalize_target(t) for t in targets]

    # iterate per image
    for out, tgt in zip(outputs, normalized_targets):
        # filter preds by score
        pred_boxes = out.get('boxes', torch.zeros((0,4))).detach().cpu()
        pred_scores = out.get('scores', None)
        if pred_scores is not None:
            pred_scores = pred_scores.detach().cpu()
            keep = pred_scores >= SCORE_THR
            if keep.numel() > 0:
                pred_boxes = pred_boxes[keep]
            else:
                pred_boxes = pred_boxes[[]]  # empty

        gt = normalize_target(tgt)
        gt_boxes = gt['boxes']
        # Ensure tensors and on CPU for evaluation
        if isinstance(gt_boxes, torch.Tensor):
            gt_boxes = gt_boxes.detach().cpu()
        else:
            gt_boxes = torch.tensor(gt_boxes, dtype=torch.float32)

        # skip completely empty entries safely
        if pred_boxes.numel() == 0 and gt_boxes.numel() == 0:
            continue

        # Convert normalized boxes -> pixel coords if needed
        if gt_boxes.numel() > 0:
            gt_boxes = ensure_pixel_coords(gt_boxes, IMG_SIZE)
        if pred_boxes.numel() > 0:
            pred_boxes = ensure_pixel_coords(pred_boxes, IMG_SIZE)

        # Optional debug print of ranges
        if PRINT_SAMPLE_RANGES:
            try:
                print("Pred range:", float(pred_boxes.min().item()), float(pred_boxes.max().item()))
            except Exception:
                print("Pred empty")
            try:
                print("GT range:", float(gt_boxes.min().item()), float(gt_boxes.max().item()))
            except Exception:
                print("GT empty")

        # final shape checks: must be Nx4
        if pred_boxes.numel() > 0 and pred_boxes.ndim == 1:
            pred_boxes = pred_boxes.unsqueeze(0)
        if gt_boxes.numel() > 0 and gt_boxes.ndim == 1:
            gt_boxes = gt_boxes.unsqueeze(0)

        # if still not proper shape, skip
        if pred_boxes.numel() > 0 and pred_boxes.shape[-1] != 4:
            continue
        if gt_boxes.numel() > 0 and gt_boxes.shape[-1] != 4:
            continue

        # greedy match
        tp, fp, fn = greedy_iou_match(pred_boxes, gt_boxes, iou_thr=IOU_THR)
        total_tp += tp
        total_fp += fp
        total_fn += fn
        total_images += 1

# - finalize metrics
elapsed = time.time() - start_time
precision = total_tp / (total_tp + total_fp + 1e-12) if (total_tp + total_fp) > 0 else 0.0
recall = total_tp / (total_tp + total_fn + 1e-12) if (total_tp + total_fn) > 0 else 0.0
map_approx = 0.5 * (precision + recall)  # simplified approximation
fps = (total_images / elapsed) if elapsed > 0 else 0.0

print("\n===== SSD Evaluation Summary =====")
print(f"Images evaluated (non-empty pairs): {total_images}")
print(f"TP: {total_tp}  FP: {total_fp}  FN: {total_fn}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"mAP (approx): {map_approx:.4f}")
print(f"FPS (images/sec): {fps:.2f}")

# - save results
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
out_file = RESULTS_DIR / "ssd300_eval_summary.txt"
with open(out_file, "w") as f:
    f.write(f"Images evaluated: {total_images}\n")
    f.write(f"TP: {total_tp}\nFP: {total_fp}\nFN: {total_fn}\n")
    f.write(f"Precision: {precision:.4f}\nRecall: {recall:.4f}\nmAP_approx: {map_approx:.4f}\nFPS: {fps:.2f}\n")

print(f"\nResults saved: {out_file}")

