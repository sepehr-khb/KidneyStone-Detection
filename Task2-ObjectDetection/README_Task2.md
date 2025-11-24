
# 🩺 Kidney Stone Detection — Object Detection with YOLO

**End-to-End Medical AI Pipeline (Classification → Pseudo-Labeling → Detection)**
CT-Scan–based detection of kidney stones using **YOLO** and **PyTorch/Ultralytics**.

# 🌟 Link to the main project implementation on Kaggle: [Link Project on Kaggle](https://www.kaggle.com/code/sepehrkh/task-2-kidney-stone-detection-using-yolos-ssd)
---

## 🚀 1. Project Overview

This repository implements a **two-stage clinical AI workflow** for detecting kidney stones:

### **Task 1 — Binary Classification (Stone vs No-Stone)**

A high-recall classifier identifies whether a CT slice contains a kidney stone.

### **Task 2 — Object Detection (Bounding Box Localization)**

YOLO models localize the stone with high precision using pseudo-labels derived from Task1.

The goal is to create a **lightweight, reliable, and clinically usable detection system** optimized for **recall**, ensuring minimal missed cases while maintaining strong mAP and precision.

### 📊 **Dataset:**

	- [Kidney Stone Images with Bounding Box Annotations](https://www.kaggle.com/datasets/safurahajiheidari/kidney-stone-images)

	- [Kidney Stone | Classification and Object Detection](https://www.kaggle.com/datasets/imtkaggleteam/kidney-stone-classification-and-object-detection)

	- [kidney-stone-task1-predictions](https://www.kaggle.com/datasets/sepehrkh/kidney-stone-task1-predictions)


---

## 📦 2. Repository Structure

```
KidneyStone-Detection/
├── notebooks/          # Kaggle notebooks: training/testing for Task1 & Task2
├── src/                # Core pipeline code (training, evaluation, utilities)
├── pseudo_labels/      # YOLO-format labels auto-generated from Task1 outputs
├── results/            # Final metrics, charts, predictions, tables
│   └── figures/        # Visualization plots for Task2 comparisons
├── configs/            # YOLO configs (dataset.yaml, hyperparameters)
├── models/             # Final trained weights (ignored in repo)
├── data/               # Dataset (ignored, fetched via Kaggle)
├── README.md           # Project documentation (this file)
├── requirements.txt
└── .gitignore
```

---

## 📝 3. Dataset Summary (Official Split)

Dataset includes CT kidney images with YOLO labels:

| Split     | Images | Labels |
| --------- | ------ | ------ |
| **Train** | 1054   | 1054   |
| **Valid** | 123    | 123    |
| **Test**  | 123    | 123    |

The clean 80/10/10 split ensures robust evaluation and reproducibility.

---

## 🧩 4. Stage 1 — Task1: Binary Classification

Task1 determines whether an image contains a kidney stone.

### 🎯 Objective

Maximize **Recall**, ensuring no stone-containing CT images are missed.

### ⭐ Final Performance

* **Recall ≈ 99.8%**
* Nearly zero false negatives
* Output used to generate pseudo-labels for Task2
* Predictions saved as `.csv` and `.json`

---

## 📝 5. Pseudo-Labeling Pipeline (Task1 → Task2)

We generated bounding boxes only for **Task1-positive** cases to guarantee label precision.
📌 with:
	`Confidence Threshold=0.9` & `Yolo Confidence=0.1`

### ✔ Key Facts

* **455 images** were input for pseudo-labeling
* Only **73 images** contained YOLO-detectable stones
* This is normal for medical CT datasets
* Produces a **clean, high-precision training set** for Task2

### YOLO pseudo-label format (example):

```
0 x_center y_center width height
```

---

## 🧠 6. Stage 2 — Task2: Object Detection

We trained multiple object detectors:

### 🟦 YOLO Models

* YOLOv8n / v8s
* YOLO11n / YOLO11s / YOLO11m

### 🟧 Baseline

* **SSD300 (VGG-16)**

  * Consistent with literature, SSD performs poorly for tiny medical targets
  * Achieved **≈ 0 mAP**, validating the difficulty and dataset characteristics.

---

## ⚙️ 7. Training Strategy

### Phase 1 — Rapid Comparison

* 10 epochs
* Determine stable candidates

### Phase 2 — Final Training

* 50 epochs
* Metrics recorded:

  * **mAP@50**, **mAP@50-95**
  * **Precision**, **Recall**, **F1-score**

### Optimization Priorities

1. **Recall (clinical importance)**
2. mAP
3. Precision

---

## 🥇 8. Final Results (Epochs = 50)

| Model       | mAP@50     | Precision  | Recall     |
| ----------- | ---------- | ---------- | ---------- |
| **YOLO11s** | **0.7786** | **0.8367** | **0.7414** |
| YOLOv8n     | 0.7634     | 0.7953     | 0.7015     |

### 🔍 Interpretation

* **YOLO11s = Best Overall**

  * Highest mAP & Precision
  * Best for clinical reliability

* **YOLOv8n = Best Lightweight Model**

  * Very close performance
  * Ideal for mobile & real-time deployment

---

## 📊 9. Generalization Test (on Task1 Images)

After training, both models were evaluated on all Task1 images:

| Model   | mAP50     | Precision | Recall    |
| ------- | --------- | --------- | --------- |
| YOLOv8n | **0.709** | 0.724     | **0.629** |
| YOLO11s | 0.645     | **0.734** | 0.566     |

### Insight

* YOLOv8n generalizes slightly better to unseen CT images
* YOLO11s remains more precise

Both are stable and clinically reasonable.

---

## 🧠 10. Why SSD Failed (Scientific Explanation)

SSD300 cannot localize kidney stones because:

* Stones are **small, dense, high-contrast micro-objects**
* SSD lacks **FPN / PAN**
* Anchor sizes unsuitable
* Poor feature extraction for medical texture

This confirms YOLO’s suitability.

---

# 🧾 11. Final Conclusion

1. A full **end-to-end medical AI detection system** was successfully built.
2. Task1 produced **high-recall predictions**, enabling reliable pseudo-labels.
3. Task2 achieved **mAP≈0.78** using YOLO11s (excellent for medical CT).
4. YOLOv8n provides lightweight, near-real-time deployment capability.
5. All metrics behave logically and match scientific literature.
6. SSD baseline validates the necessity of advanced detectors.

---

## 🔁 12. Reproduce This Project

```bash
git clone https://github.com/YourUsername/KidneyStone-Detection.git
cd KidneyStone-Detection

pip install -r requirements.txt

# Download dataset
kaggle datasets download -d <dataset>
unzip dataset.zip -d data/

# Train YOLO
yolo train model=yolo11s.yaml data=configs/kidney.yaml epochs=50 imgsz=640

# Evaluate
yolo val model=runs/detect/train/weights/best.pt data=configs/kidney.yaml
```

---

# 📚 13. References

* **Ultralytics YOLOv8 Documentation**
* **Ultralytics YOLO11 Documentation**
* YOLO blog: Tumor & lesion detection
* Redmon et al. “You Only Look Once”
* Liu et al. “SSD: Single Shot MultiBox Detector”
* TorchVision Detection Tutorial
* COCO Evaluation Toolkit (pycocotools)
* Multiple Kaggle notebooks and medical CT detection references
* [https://docs.ultralytics.com](https://docs.ultralytics.com)
* [https://pytorch.org/vision](https://pytorch.org/vision)
* [https://eajournals.org/.../Real-Time-Object-Detection.pdf](https://eajournals.org/.../Real-Time-Object-Detection.pdf)
* [https://www.jidhealth.com/.../article/view/313](https://www.jidhealth.com/.../article/view/313)

---

## 📬 Contact

For questions or collaborations:
**Kaggle:**[@sepehrkh](https://www.kaggle.com/sepehrkh)
**GitHub:** [@sepehr-khb](https://github.com/sepehr-khb)
**LinkedIn:** [Sepehr Khalili](https://www.linkedin.com/in/sepehr-khalilib/)
---

## 🔗 Source Challenge / Inspiration
This project was initially inspired by the IMT Kidney Stone Challenge:
https://github.com/MrezaMomeni/IMT

