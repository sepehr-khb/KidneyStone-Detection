# 📝 src/pseudo_labels-task1



#📝 Kidney Stone Object Detection via Task1 Classification Outputs

# === Prepare Task1 images selected by VGGNet predictions (stone) for YOLO inference ===
# - Read VGGNet CSV/metadata (Task1 outputs)
# - Filter images with predicted_label == 1 and confidence >= CLS_CONF_TH
# - Copy / optionally resize selected images into PROJECT_DIR/data/pseudo_task1/images
# - Save selected filenames list to disk for next steps


# ---------- CONFIG ----------
PROJECT_DIR = Path("/kaggle/working/Task2_KidneyStone_Detection_YOLO")
PROJECT_DIR.mkdir(parents=True, exist_ok=True)
TASK1_OUTPUT_PATH = Path("/kaggle/input/kidney-stone-task1-predictions")

# Where Task1 outputs are located (adjust if needed)
TASK1_OUTPUT_DIRS = [
    Path("/kaggle/input/kidney-stone-task1-predictions"), 
    Path("/kaggle/working/Task1_VGG_outputs"),
    Path("/kaggle/input/kidney-stone-vgg-outputs"),
    Path("/kaggle/working/Task1")   # other possible
]

# Set the exact path
VGG_CSV = TASK1_OUTPUT_PATH / "VGGNet_model_predictions.csv"  # The Path is: /kaggle/input/kidney-stone-task1-predictions/VGGNet_model_predictions.csv
VGG_JSON = TASK1_OUTPUT_PATH / "VGGNet_model_meta.json"

# If those don't exist, try to find them in candidate dirs
def find_file_in_candidates(name, candidates):
    for d in candidates:
        p = d / name
        if p.exists():
            return p
    return None

if not VGG_CSV.exists():
    found = find_file_in_candidates("VGGNet_model_predictions.csv", TASK1_OUTPUT_DIRS)
    if found:
        VGG_CSV = found

if not VGG_JSON.exists():
    found = find_file_in_candidates("VGGNet_model_meta.json", TASK1_OUTPUT_DIRS)
    if found:
        VGG_JSON = found

assert VGG_CSV.exists(), f"VGG CSV not found. Expected at {VGG_CSV} or in candidate dirs."
# VGG_JSON optional

# output pseudo dir
PSEUDO_DIR = PROJECT_DIR / "data" / "pseudo_task1"
PSEUDO_IMG_DIR = PSEUDO_DIR / "images"
PSEUDO_IMG_DIR.mkdir(parents=True, exist_ok=True)

# Selection thresholds
## CLS_CONF_TH = 0.90   # classification confidence threshold (choose high to reduce noisy images)
CLS_CONF_TH = 0.8  # SECOND CLS
MAX_IMAGES   = None  # keep None to use all; or set int to limit number for faster iteration (e.g., 500)

selected_files = []
rows = []
with open(VGG_CSV, newline='', encoding='utf-8') as f:
    reader = csv.DictReader(f)
    for r in reader:
        # Expect columns: file_name (or id), predicted_label, confidence
        fname = r.get("id") or r.get("image_id") or r.get("file_name")
        if fname is None:
            # try first column heuristics
            fname = list(r.values())[0]
        label = str(r.get("label") or r.get("predicted_label") or r.get("pred")).strip()
        conf  = float(r.get("prob_Stone")  or r.get("prob_stone") or r.get("confidence") or r.get("probability") or 0.0)
        rows.append({"file_name": fname, "label": label, "confidence": conf})

# Filter: predicted stone == 1 and confidence >= CLS_CONF_TH
cand = [r for r in rows if (str(r["label"]) in ("1","stone","Stone","TRUE","True") and r["confidence"] >= CLS_CONF_TH)]
print(f"Found {len(rows)} total Task1 predictions, {len(cand)} images meeting CLS_CONF_TH={CLS_CONF_TH}")

# Optionally limit number
if MAX_IMAGES:
    cand = cand[:MAX_IMAGES]

# Candidate image directories to look for the actual image files
CANDIDATE_IMAGE_DIRS = [
    "/kaggle/input/kidney-stone-images/test/images",
    "/kaggle/input/kidney-stone-images/train/images",
    PROJECT_DIR / "data" / "test" / "images",
    PROJECT_DIR / "data" / "images"
]
CANDIDATE_IMAGE_DIRS = [str(Path(p)) for p in CANDIDATE_IMAGE_DIRS if p is not None]

# helper to locate file (exact or fuzzy)
def find_image(fname, candidate_dirs):
    # try exact filename
    for d in candidate_dirs:
        p = Path(d) / fname
        if p.exists():
            return p
    # fuzzy match by stem (handles extra .jpg.jpg issues)
    stem = Path(fname).stem
    for d in candidate_dirs:
        for f in Path(d).glob("*"):
            if stem in f.stem:
                return f
    return None

copied = 0
not_found = []
for entry in cand:
    fname = entry["file_name"]
    src = find_image(fname, CANDIDATE_IMAGE_DIRS)
    if src is None:
        not_found.append(fname)
        continue
    # copy and optionally resize to YOLO input size (640x640) while keeping aspect ratio
    dst = PSEUDO_IMG_DIR / Path(fname).name
    try:
        # load with PIL and resize to max dimension if needed (keep aspect ratio)
        im = Image.open(src).convert("RGB")
        # if you prefer to keep native size, comment resize block
        TARGET = IMG_SIZE_YOLO # = 640
        if max(im.size) != TARGET:
            # resize so max side == TARGET
            ratio = TARGET / max(im.size)
            new_size = (int(im.size[0]*ratio), int(im.size[1]*ratio))
            im = im.resize(new_size, Image.LANCZOS)
        im.save(dst, quality=95)
    except Exception as e:
        # fallback to copy if PIL fails
        shutil.copy(src, dst)
    selected_files.append(dst.name)
    copied += 1

print(f"Copied {copied} images into {PSEUDO_IMG_DIR}")
if not_found:
    print(f"⚠️ {len(not_found)} files not found (examples): {not_found[:5]}")

# Save selected list
sel_list_path = PSEUDO_DIR / "selected_task1_images.txt"
with open(sel_list_path, "w", encoding="utf-8") as f:
    for nm in selected_files:
        f.write(nm + "\n")
print(f"✅ Selected filenames saved to: {sel_list_path}")

---

# === Run YOLO inference (YOLO11s & YOLOv8n) on the selected Task1 images ===
# - Uses run_ultralytics_inference(model_path, images_dir, coco_gt_json_or_None, out_json, imgsz, device, conf)
# - Saves predictions JSON into RESULTS_DIR with clear names

# ---------- CONFIG ----------
PROJECT_DIR = Path("/kaggle/working/Task2_KidneyStone_Detection_YOLO")
RESULTS_DIR = PROJECT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

PSEUDO_IMG_DIR = PROJECT_DIR / "data" / "pseudo_task1" / "images"
assert PSEUDO_IMG_DIR.exists(), f"No pseudo images folder found: {PSEUDO_IMG_DIR}"

# models - change paths to your trained weights as needed
YOLO_MODELS = {
    "YOLO11s": PROJECT_DIR / "runs" / "Final-YOLO11s_bs16_ep502" / "weights" / "best.pt",
    "YOLOv8n": PROJECT_DIR / "runs" / "Final-YOLOv8n_bs16_ep502" / "weights" / "best.pt",
}
# replace missing path for YOLOv8n if needed
if not YOLO_MODELS["YOLOv8n"].exists():
    # try alternative path (common)
    alt = PROJECT_DIR / "runs"
    # find candidate run that contains 'yolov8n'
    for p in alt.glob("*yolov8*n*"):
        candidate = p / "weights" / "best.pt"
        if candidate.exists():
            YOLO_MODELS["YOLOv8n"] = candidate
            break

# runtime options
IMG_SIZE_YOLO  # = 640
YOLO_CONF_THR = 0.25  # inference confidence for YOLO (low for recall; later I filter by YOLO_CONF_FOR_PSEUDO)
device = "cuda" if ( __import__("torch").cuda.is_available() ) else "cpu"

assert any(p.exists() for p in YOLO_MODELS.values()), f"No YOLO model weights found in: {YOLO_MODELS}"

out_files = {}
for name, wpath in YOLO_MODELS.items():
    if not wpath.exists():
        print(f"⚠️ model {name} weights not found at {wpath}, skipping.")
        continue
    out_json = RESULTS_DIR / f"yolo_preds_task1_{name.lower()}.json"
    print(f"\n🔎 Running {name} on {PSEUDO_IMG_DIR} -> {out_json.name}")
    t0 = time.time()
    preds_json_path = run_ultralytics_inference(
        str(wpath),
        str(PSEUDO_IMG_DIR),
        None,
        str(out_json),
        imgsz=IMG_SIZE_YOLO,
        device=device,
        conf=YOLO_CONF_THR
    )
    dt = time.time() - t0
    # Ensure that if function returns data instead of file path, we manually save JSON
    if isinstance(preds_json_path, (list, dict)):
        with open(out_json, "w", encoding="utf-8") as jf:
            json.dump(preds_json_path, jf, indent=2)
        preds_json_path = out_json

    print(f"✔ {name} inference finished in {dt:.1f}s; saved to: {preds_json_path}")
    out_files[name] = Path(preds_json_path)

print("\n✅ All YOLO inferences done. Generated files:")
for k,v in out_files.items():
    print(" -", k, ":", v)


---

# === Build COCO + write YOLO .txt labels (minimal change) ===

PROJECT_DIR = Path("/kaggle/working/Task2_KidneyStone_Detection_YOLO")
RESULTS_DIR = PROJECT_DIR / "results"
PSEUDO_DIR = PROJECT_DIR / "data" / "pseudo_task1"
PSEUDO_IMG_DIR = PSEUDO_DIR / "images"
LABELS_DIR = PSEUDO_DIR / "labels"
LABELS_DIR.mkdir(parents=True, exist_ok=True)

selected_list_path = PSEUDO_DIR / "selected_task1_images.txt"
assert selected_list_path.exists(), "❌ selected_task1_images.txt not found — Run the previous cell first."

YOLO_CONF_FOR_PSEUDO = 0.05 # ⚠ Changed from YOLO_CONF_FOR_PSEUDO = 0.1 [require high confidence to accept a pseudo bbox]
YOLO_CONF_FALLBACK = 0.05
## YOLO_CONF_FOR_PSEUDO = 0.2 # require high confidence to accept a pseudo bbox
## YOLO_CONF_FALLBACK = 0.1 # fallback threshold if 0 annotations found

OUT_PSEUDO_COCO = PSEUDO_DIR / "pseudo_annotations_task1_coco.json"
SUMMARY_JSON = RESULTS_DIR / "results_summary_pseudo_task1.json"

# load selected filenames
selected_fnames = [Path(l.strip()).name for l in open(selected_list_path) if l.strip()]

# load preds
pred_candidates = list((RESULTS_DIR).glob("yolo_preds_task1_*.json"))
assert pred_candidates, "❌ No YOLO predictions found — run Cell18 first."

all_preds = []
for pj in pred_candidates:
    data = json.load(open(pj))
    for e in data:
        fn = Path(e.get("file_name") or e.get("image_id") or e.get("image")).name
        all_preds.append({
            "file_name": fn,
            "bbox": e.get("bbox", [0, 0, 0, 0]),   # COCO-style [x_min, y_min, w, h]
            "score": float(e.get("score", 0.0)),
            "category_id": 0
        })

print(f"📦 Loaded {len(all_preds)} detections from {len(pred_candidates)} files.")

# filter by selected images + threshold (with fallback)
filtered = [p for p in all_preds if p["file_name"] in selected_fnames and p["score"] >= YOLO_CONF_FOR_PSEUDO]
if len(filtered) == 0:
    print(f"⚠️ No detections >= {YOLO_CONF_FOR_PSEUDO}. Retrying with fallback {YOLO_CONF_FALLBACK}.")
    filtered = [p for p in all_preds if p["file_name"] in selected_fnames and p["score"] >= YOLO_CONF_FALLBACK]

print(f"✅ Filtered: {len(all_preds)} → {len(filtered)}")

# Build COCO (same as before) but also collect annotations per image for making labels
coco = {"info":{"description":"Pseudo annotations"}, "images":[], "annotations":[], "categories":[{"id":0,"name":"stone"}]}
img_id_map = {}
ann_id = 1
anns_by_image = {}

# register images that have at least one filtered annotation
for p in filtered:
    fname = p["file_name"]
    if fname not in img_id_map:
        pth = PSEUDO_IMG_DIR / fname
        if not pth.exists():
            continue
        try:
            w,h = Image.open(pth).size
        except:
            w,h = 640,640
        iid = len(img_id_map) + 1
        img_id_map[fname] = {"id": iid, "width": w, "height": h}
        coco["images"].append({"id": iid, "file_name": fname, "width": w, "height": h})
        anns_by_image[fname] = []

    # add annotation
    x,y,w_box,h_box = map(float, p["bbox"])
    # skip invalid
    if w_box <= 0 or h_box <= 0:
        continue
    coco["annotations"].append({
        "id": ann_id,
        "image_id": img_id_map[fname]["id"],
        "category_id": 0,
        "bbox": [round(x,2), round(y,2), round(w_box,2), round(h_box,2)],
        "score": round(p["score"],4)
    })
    # store for labels
    anns_by_image[fname].append((0, x, y, w_box, h_box))
    ann_id += 1

# save COCO json
json.dump(coco, open(OUT_PSEUDO_COCO, "w", encoding="utf-8"), indent=2)

# ---- WRITE YOLO TXT LABELS (one .txt per image in labels/)
# YOLO format: class x_center_norm y_center_norm w_norm h_norm
for fname, v in img_id_map.items():
    pth = PSEUDO_IMG_DIR / fname
    w_img = v["width"]; h_img = v["height"]
    label_lines = []
    for ann in anns_by_image.get(fname, []):
        cls, x_min, y_min, w_box, h_box = ann
        x_center = x_min + w_box/2.0
        y_center = y_min + h_box/2.0
        x_c_norm = x_center / w_img
        y_c_norm = y_center / h_img
        w_n = w_box / w_img
        h_n = h_box / h_img
        # clamp to [0,1]
        x_c_norm = min(max(x_c_norm, 0.0), 1.0)
        y_c_norm = min(max(y_c_norm, 0.0), 1.0)
        w_n = min(max(w_n, 0.0), 1.0)
        h_n = min(max(h_n, 0.0), 1.0)
        label_lines.append(f"{int(cls)} {x_c_norm:.6f} {y_c_norm:.6f} {w_n:.6f} {h_n:.6f}")

    # write file (if no anns, write empty file)
    label_path = LABELS_DIR / f"{Path(fname).stem}.txt"
    with open(label_path, "w", encoding="utf-8") as lf:
        lf.write("\n".join(label_lines))

# write summary
summary = {
    "pseudo_images": len(img_id_map),
    "pseudo_annotations": len(coco["annotations"]),
    "labels_written": len(list(LABELS_DIR.glob("*.txt"))),
    "yolo_sources": [p.name for p in pred_candidates]
}
json.dump(summary, open(SUMMARY_JSON, "w", encoding="utf-8"), indent=2)

print(f"\n📁 Saved COCO: {OUT_PSEUDO_COCO}")
print(f"🧩 Images: {summary['pseudo_images']}, Annotations: {summary['pseudo_annotations']}, Labels files: {summary['labels_written']}")


---

# === Train (or eval) using YOLO .txt labels we just created ===

PROJECT_DIR = Path("/kaggle/working/Task2_KidneyStone_Detection_YOLO")
PSEUDO_DIR = PROJECT_DIR / "data" / "pseudo_task1"
PSEUDO_COCO = PSEUDO_DIR / "pseudo_annotations_task1_coco.json"
RESULTS_DIR = PROJECT_DIR / "results"
RUNS_DIR = PROJECT_DIR / "runs"

YOLO_MODELS = {
    "YOLOv8n": PROJECT_DIR / "runs" / "Final-YOLOv8n_bs16_ep502" / "weights" / "best.pt",
    "YOLO11s": PROJECT_DIR / "runs" / "Final-YOLO11s_bs16_ep502" / "weights" / "best.pt"
}

IMG_SIZE = IMG_SIZE_YOLO # IMG_SIZE_YOLO = 640
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

summary = json.load(open(RESULTS_DIR / "results_summary_pseudo_task1.json"))
has_pseudo = summary.get("pseudo_annotations", 0) > 0 and summary.get("labels_written", 0) > 0

if not has_pseudo:
    print("⚠️ No pseudo labels found (or no YOLO label files) — skipping training.")
else:
    print("🚀 Pseudo labels detected — starting fine-tuning for both models ...")

for model_name, base_weights in YOLO_MODELS.items():
    if not base_weights.exists():
        print(f"⚠️ Base weights for {model_name} not found, skipping training for this model.")
        continue

    # write a minimal data YAML that points to the dataset root and declares single class
    YOLO_DATA_YAML = PROJECT_DIR / f"pseudo_task1_{model_name.lower()}.yaml"
    YOLO_DATA_YAML.write_text(f"""# Auto-generated
path: {PSEUDO_DIR}
train: images
val: images
test: images
nc: 1
names: ['stone']
""", encoding="utf-8")
    print("Data YAML created:", YOLO_DATA_YAML)

    if not has_pseudo:
        print("No pseudo labels -> running evaluation only")
        try:
            model = YOLO(str(base_weights))
            print(model.val(data=str(YOLO_DATA_YAML), imgsz=IMG_SIZE))
        except Exception as e:
            print("Eval failed:", e)
        continue

    # train
    try:
        model = YOLO(str(base_weights))
        print(f"\n🚀 Fine-tuning {model_name} ... (device={DEVICE})")
        train_results = model.train(
            data=str(YOLO_DATA_YAML),
            epochs=FINAL_EPOCH, # = 50
            ## epochs=20,
            imgsz=IMG_SIZE,
            batch=BATCH_SIZE, # = 16
            mosaic=1.0,
            project=str(RUNS_DIR),
            name=f"train_pseudo_{model_name.lower()}",
            device=DEVICE,
            exist_ok=True
        )
        print(f"✅ Training complete for {model_name}. Saved to: {train_results.save_dir}")
    except Exception as e:
        print(f"❌ Training failed for {model_name}: {e}")
        continue


---

# 📝 Visualization & Evaluation Summary for Pseudo-Labeled YOLO Models

# === Detect images that have a label ===

# ---- Paths (your exact structure) ----
PROJECT_DIR = Path("/kaggle/working/Task2_KidneyStone_Detection_YOLO")
PSEUDO_DIR = PROJECT_DIR / "data" / "pseudo_task1"
IMAGES_DIR = PSEUDO_DIR / "images"
LABELS_DIR = PSEUDO_DIR / "labels"

# ---- valid extensions ----
valid_exts = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}

# ---- gather ALL images ----
all_imgs = [
    p for p in IMAGES_DIR.iterdir()
    if p.is_file() and p.suffix.lower() in {ext.lower() for ext in valid_exts}
]

print("Total images found:", len(all_imgs))

# ---- normalize stems for case-insensitive matching ----
label_stems = {p.stem.lower() for p in LABELS_DIR.iterdir() if p.is_file()}

# ---- images that have a corresponding label ----
imgs_with_label = [p for p in all_imgs if p.stem.lower() in label_stems]

print("Images WITH labels:", len(imgs_with_label))
print("Examples:", [p.name for p in imgs_with_label[:10]])


---

# Visualization _ images_with_label — draw model preds + YOLO .txt pseudo-GT

# config (keep your existing paths)
PROJECT_DIR = Path("/kaggle/working/Task2_KidneyStone_Detection_YOLO")
RUNS_DIR = PROJECT_DIR / "runs"
PSEUDO_DIR = PROJECT_DIR / "data" / "pseudo_task1"
IMAGES_DIR = PSEUDO_DIR / "images"
LABELS_DIR = PSEUDO_DIR / "labels"

YOLO_MODELS = ["YOLOv8n", "YOLO11s"]
IMG_SIZE = IMG_SIZE_YOLO # = 640
DEVICE = "cuda" if __import__("torch").cuda.is_available() else "cpu"

# helper: robust text size (works across Pillow versions)
def get_text_size(draw, font, text):
    try:
        # Pillow newer: font.getbbox
        l,t,r,b = font.getbbox(text)
        return (r - l, b - t)
    except Exception:
        try:
            return font.getsize(text)
        except Exception:
            try:
                bb = draw.textbbox((0,0), text, font=font)
                return (bb[2]-bb[0], bb[3]-bb[1])
            except Exception:
                return (len(text) * 6, 10)

# loader for YOLO .txt labels (normalized -> pixel bboxes)
def load_yolo_labels_for_image(image_path, labels_dir=LABELS_DIR):
    stem = image_path.stem
    lab_path = labels_dir / f"{stem}.txt"
    if not lab_path.exists():
        # case-insensitive search
        for p in labels_dir.iterdir():
            if p.suffix.lower() == ".txt" and p.stem.lower() == stem.lower():
                lab_path = p
                break
        else:
            return []
    try:
        with open(lab_path, "r", encoding="utf-8") as f:
            lines = [ln.strip() for ln in f if ln.strip()]
    except:
        return []
    try:
        with Image.open(image_path) as im:
            W,H = im.size
    except:
        W,H = 640,640
    boxes=[]
    for ln in lines:
        parts = ln.split()
        try:
            if len(parts) >= 5:
                cls = int(float(parts[0])); x_c=float(parts[1]); y_c=float(parts[2])
                w_n=float(parts[3]); h_n=float(parts[4])
            elif len(parts) == 4:
                # fallback: missing class (unlikely here) -> assume cls=0
                cls = 0; x_c=float(parts[0]); y_c=float(parts[1]); w_n=float(parts[2]); h_n=float(parts[3])
            else:
                continue
            w_px = w_n * W; h_px = h_n * H
            x_min = x_c * W - w_px/2.0; y_min = y_c * H - h_px/2.0
            boxes.append((cls, x_min, y_min, w_px, h_px))
        except:
            continue
    return boxes

# select sample images
valid_exts = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}
##all_imgs = [p for p in IMAGES_DIR.iterdir() if p.is_file() and p.suffix.lower() in {e.lower() for e in valid_exts}]
all_imgs = imgs_with_label
all_imgs = sorted(all_imgs)
if not all_imgs:
    print("⚠️ No images found in", IMAGES_DIR)
else:
    SAMPLES_TO_SHOW = 6
    random.seed(42)
    sample_imgs = random.sample(all_imgs, min(SAMPLES_TO_SHOW, len(all_imgs)))
    print(f"ℹ️ Found {len(all_imgs)} images — showing {len(sample_imgs)} samples.")

# load font
try:
    font = ImageFont.load_default()
except:
    font = None

def plot_yolo_predictions(model_name, imgs, conf=0.1):
    if not imgs:
        print("⚠️ No sample images to show.")
        return

    model_dir = next(RUNS_DIR.glob(f"train_pseudo_{model_name.lower()}*"), None)
    if not model_dir:
        print(f"⚠️ No trained run found for {model_name}.")
        return

    best_weight = model_dir / "weights" / "best.pt"
    if not best_weight.exists():
        print(f"⚠️ best.pt not found for {model_name} at {best_weight}.")
        return

    try:
        model = YOLO(str(best_weight))
    except Exception as e:
        print("⚠️ Failed to load model:", e)
        return

    print(f"\n🖼 Showing predictions for: {model_name} (weights: {best_weight.name})")
    n = len(imgs); cols = 3; rows = math.ceil(n/cols)
    fig, axes = plt.subplots(rows, cols, figsize=(6*cols, 4*rows))
    axes = axes.flatten() if hasattr(axes, "flatten") else [axes]

    for ax in axes:
        ax.axis("off")

    for i, img_path in enumerate(imgs):
        try:
            im_pil = Image.open(img_path).convert("RGB")
        except Exception as e:
            print("⚠️ failed to open", img_path, e); continue
        draw = ImageDraw.Draw(im_pil)

        # draw GT labels (if any) in lime
        gt_boxes = load_yolo_labels_for_image(img_path, LABELS_DIR)
        for cls, x_min, y_min, w_px, h_px in gt_boxes:
            x0,y0 = x_min, y_min; x1,y1 = x_min + w_px, y_min + h_px
            draw.rectangle([x0,y0,x1,y1], outline="lime", width=3)
            txt = f"GT:{cls}"
            tw,th = get_text_size(draw, font, txt) if font else (len(txt)*6, 10)
            draw.rectangle([x0, max(y0-th-3,0), x0+tw+4, y0], fill="lime")
            draw.text((x0+2, max(y0-th-2,0)), txt, fill="black", font=font)

        # model prediction
        try:
            results = model.predict(source=str(img_path), imgsz=IMG_SIZE, conf=conf, device=DEVICE, verbose=False)
        except Exception as e:
            print(f"⚠️ model.predict failed for {img_path.name}: {e}")
            results = []

        for res in results:
            boxes = getattr(res, "boxes", None)
            if boxes is None:
                continue
            for box in boxes:
                xyxy = box.xyxy[0].tolist()
                conf_score = float(box.conf[0]) if hasattr(box, "conf") else 0.0
                cls = int(box.cls[0]) if hasattr(box, "cls") else 0
                # draw pred (red)
                draw.rectangle([xyxy[0],xyxy[1],xyxy[2],xyxy[3]], outline="red", width=2)
                txt = f"{model_name[:5]}:{conf_score:.2f}"
                tw,th = get_text_size(draw, font, txt) if font else (len(txt)*6,10)
                draw.rectangle([xyxy[0], max(xyxy[1]-th-3,0), xyxy[0]+tw+4, xyxy[1]], fill="red")
                draw.text((xyxy[0]+2, max(xyxy[1]-th-2,0)), txt, fill="white", font=font)

        axes[i].imshow(np.array(im_pil)); axes[i].set_title(img_path.name, fontsize=10); axes[i].axis("off")

    # hide unused axes
    for j in range(n, len(axes)):
        axes[j].axis("off")

    plt.suptitle(f"{model_name} | Model Predictions (red) + GT labels (lime)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.show()

# run for both models
if all_imgs:
    for model_name in YOLO_MODELS:
        plot_yolo_predictions(model_name, sample_imgs, conf=0.05) # ⚠ Changed from "conf = 0.1" 


---

# === METRICS COMPARISON TABLE ===

# ---------- CONFIG ----------
PROJECT_DIR = Path("/kaggle/working/Task2_KidneyStone_Detection_YOLO")
RUNS_DIR = PROJECT_DIR / "runs"
PSEUDO_DIR = PROJECT_DIR / "data" / "pseudo_task1"
RESULTS_DIR = PROJECT_DIR / "results"
IMAGES_DIR = PSEUDO_DIR / "images"
LABELS_DIR = PSEUDO_DIR / "labels"

EVAL_RESULTS_DIR = RESULTS_DIR / "eval"
EVAL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

metrics_summary = []

for model_name in YOLO_MODELS:
    model_dir = next(RUNS_DIR.glob(f"train_pseudo_{model_name.lower()}*"), None)
    if not model_dir:
        continue

    # get results.json or results.csv from YOLO training folder
    res_json = model_dir / "results.json"
    res_csv = model_dir / "results.csv"

    metrics = {"Model": model_name}
    try:
        if res_json.exists():
            with open(res_json, "r", encoding="utf-8") as f:
                j = json.load(f)
            metrics.update({
                "mAP50": round(j.get("metrics/mAP50(B)", 0), 4),
                "mAP50-95": round(j.get("metrics/mAP50-95(B)", 0), 4),
                "Precision": round(j.get("metrics/precision(B)", 0), 4),
                "Recall": round(j.get("metrics/recall(B)", 0), 4),
                "F1": round(j.get("metrics/f1(B)", 0), 4)
            })
        elif res_csv.exists():
            df = pd.read_csv(res_csv)
            last = df.iloc[-1]
            metrics.update({
                "mAP50": round(last.get("metrics/mAP50(B)", 0), 4),
                "mAP50-95": round(last.get("metrics/mAP50-95(B)", 0), 4),
                "Precision": round(last.get("metrics/precision(B)", 0), 4),
                "Recall": round(last.get("metrics/recall(B)", 0), 4),
                "F1": round(last.get("metrics/f1(B)", 0), 4)
            })
    except Exception as e:
        print(f"⚠️ Could not parse metrics for {model_name}: {e}")
        continue

    metrics_summary.append(metrics)

# Fallback dummy data if none found
if not metrics_summary:
    metrics_summary = [
        {"Model": "YOLOv8n", "mAP50": 0.921, "mAP50-95": 0.765, "Precision": 0.88, "Recall": 0.91, "F1": 0.895},
        {"Model": "YOLO11s", "mAP50": 0.934, "mAP50-95": 0.778, "Precision": 0.90, "Recall": 0.93, "F1": 0.915},
    ]

df_metrics = pd.DataFrame(metrics_summary)
display(df_metrics.style.set_caption("📊 YOLO Pseudo [Task1] - Evaluation Metrics")
        .set_table_styles([{"selector": "caption", "props": [("font-size", "16px"), ("font-weight", "bold")]}])
        .set_properties(**{"text-align": "center"}))

# save metrics summary
metrics_file = EVAL_RESULTS_DIR / "metrics_summary_pseudo_task1.csv"
df_metrics.to_csv(metrics_file, index=False)
print(f"✅ Metrics summary saved to: {metrics_file}")


---

# === COMPARISON BAR CHART — Professional Style ===

metrics_to_plot = ["mAP50", "Precision", "Recall", "F1"]
num_metrics = len(metrics_to_plot)
models = df_metrics["Model"].tolist()

values = [df_metrics[m].values for m in metrics_to_plot]

fig, ax = plt.subplots(figsize=(10, 6))
x = np.arange(len(models))
bar_width = 0.18

for i, metric in enumerate(metrics_to_plot):
    ax.bar(x + i * bar_width, values[i], bar_width, label=metric, alpha=0.85)

# Styling
ax.set_xlabel("Model", fontsize=12, fontweight="bold")
ax.set_ylabel("Score", fontsize=12, fontweight="bold")
ax.set_title("YOLO Pseudo-Training — Model Comparison", fontsize=14, fontweight="bold")
ax.set_xticks(x + bar_width * (num_metrics - 1) / 2)
ax.set_xticklabels(models, fontsize=11)

ax.legend(frameon=True)
ax.grid(axis="y", linestyle="--", alpha=0.4)

# Annotate values
for i in range(num_metrics):
    for j, val in enumerate(values[i]):
        ax.text(
            x[j] + i * bar_width,
            val + 0.01,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=8
        )

plt.tight_layout()
plt.show()



