
# 🩺 Kidney Stone Detection — Two-Stage Medical AI Pipeline

**Classification → Pseudo-Labeling → Object Detection (YOLO)**

This repository contains a complete **two-stage AI system** designed for detecting kidney stones in CT scan images.
The project was developed in two independent but connected tasks:

* **Task 1 — Classification:** Detect whether a CT image contains a kidney stone
* **Task 2 — Object Detection:** Localize the stone using YOLO-based detectors

Both tasks are fully documented inside their own folders.

---

## 📁 Project Structure

```
KidneyStone-Detection/
├── Task1_Classification/
│   ├── notebooks/
│   ├── results/
│   ├── README_Task1.md
│   └── src/
│
├── Task2_ObjectDetection/
│   ├── notebooks/
│   ├── pseudo_labels/
│   ├── results/
│   ├── configs/
│   ├── README_Task2.md
│   └── src/
│
├── README.md
└── README_FA.md
```

Each task contains:

* Clean project-specific documentation
* Training notebooks
* Model outputs (CSV/JSON/plots)
* Modular source code
* Exact reproduction steps

---

## 🧩 Summary of Both Tasks

### **🔵 Task 1 — Kidney Stone Classification (Binary)**

Kaggle notebook:
[https://www.kaggle.com/code/sepehrkh/task1-kidney-stone-classification-recall-99-8](https://www.kaggle.com/code/sepehrkh/task1-kidney-stone-classification-recall-99-8)

* High-recall classifier (Recall ≈ **99.8%**)
* Ensures no positive (stone) cases are missed
* Outputs of Task1 were used for **pseudo-label generation** in Task2

---

### **🟠 Task 2 — Kidney Stone Detection (YOLOs + SSD)**

Kaggle notebook:
[https://www.kaggle.com/code/sepehrkh/task-2-kidney-stone-detection-using-yolos-ssd](https://www.kaggle.com/code/sepehrkh/task-2-kidney-stone-detection-using-yolos-ssd)

* YOLOv8 & YOLO11 family tested
* SSD used as a scientific baseline
* Pseudo-labels generated from Task1
* Final best model: **YOLO11s** (mAP@50 ≈ 0.78)
* Lightweight alternative: **YOLOv8n**

Full analysis and results available in `Task2_ObjectDetection/README_Task2.md`.

---

## 🔗 Source Challenge / Inspiration

This project was initially inspired by the IMT Kidney Stone Challenge:
[https://github.com/MrezaMomeni/IMT](https://github.com/MrezaMomeni/IMT)

---

## 🎯 Purpose of This Repository

* Provide a **clinically realistic** pipeline for kidney stone detection
* Demonstrate **multi-stage medical imaging workflows**
* Support reproducibility with organized code & results
* Showcase practical experience for portfolio and professional use

---

## 📌 Notes

* Raw datasets and model weights are **not included** in the repo
* All results and figures are stored inside each task’s folder
* Instructions for running, training, and evaluation are in each task’s README

---

# 📚 License

MIT License (or your choice)

---

# 📄 Citation

If you use this project, please cite the original YOLO papers and IMT challenge.

---

## 📬 Contact

For questions or collaborations:
**Kaggle:**[@sepehrkh](https://www.kaggle.com/sepehrkh)
**GitHub:** [@sepehr-khb](https://github.com/sepehr-khb)
**LinkedIn:** [Sepehr Khalili](https://www.linkedin.com/in/sepehr-khalilib/)

---