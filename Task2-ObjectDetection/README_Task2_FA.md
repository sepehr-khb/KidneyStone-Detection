# 🩺 تشخیص سنگ کلیه — آشکارسازی با YOLO

**یک پایپ‌لاین کامل هوش مصنوعی (کلاس‌بندی → برچسب‌زنی → آشکارسازی)**
تشخیص و تعیین محدوده سنگ‌های کلیه از روی تصاویر CT.

# 🌟 شما میتوانید اجرای اصلی پروژه رو در کگل مشاهده کنید: [Link Project on kaggle] (https://www.kaggle.com/code/sepehrkh/task-2-kidney-stone-detection-using-yolos-ssd)

---

## 🚀 ۱. مرور کلی پروژه

این پروژه یک پایپ‌لاین دو مرحله‌ای ارائه می‌دهد:

### **تسک ۱ — کلاس‌بندی تصویر (وجود سنگ / عدم وجود سنگ)**

مدل با دقت بالا تشخیص می‌دهد آیا تصویر CT حاوی سنگ است یا خیر.

### **تسک ۲ — آشکارسازی (Object Detection)**

با استفاده از YOLO محدوده دقیق سنگ مشخص می‌شود.

هدف ما ساخت سیستمی **سبک، سریع، دقیق و قابل استفاده در محیط‌های بالینی** است.

### 📊 مجموعه داده های استفاده شده در پروژه:

	- [Kidney Stone Images with Bounding Box Annotations](https://www.kaggle.com/datasets/safurahajiheidari/kidney-stone-images)

	- [Kidney Stone | Classification and Object Detection](https://www.kaggle.com/datasets/imtkaggleteam/kidney-stone-classification-and-object-detection)

	- [kidney-stone-task1-predictions](https://www.kaggle.com/datasets/sepehrkh/kidney-stone-task1-predictions)

---

## 📦 ۲. ساختار مخزن (Repository)

```
KidneyStone-Detection/
├── notebooks/          
├── src/                
├── pseudo_labels/      
├── results/            
├── configs/            
├── models/             
├── data/               
├── README.md           
├── requirements.txt
└── .gitignore
```

---

## 📝 ۳. خلاصه دیتاست

| بخش        | تعداد تصاویر | لیبل |
| ---------- | ------------ | ---- |
| آموزش      | 1054         | 1054 |
| اعتبارسنجی | 123          | 123  |
| تست        | 123          | 123  |

---

## 🧩 ۴. تسک ۱ — کلاس‌بندی تصویر

### ⭐ عملکرد نهایی

* **ریکال ≈ ۹۹.۸٪**
* بدون از دست دادن موارد مثبت
* خروجی‌ها برای ساخت pseudo-label استفاده شده‌اند

---

## 📝 ۵. تولید برچسب‌های شبه‌خودکار (Pseudo-Label)

📌 با در نظر گرفتن:
- `آستانه اطمینان =0.8 و`
- `آستانه قبول باکس توسط YOLO =0.05`

* ورودی: **۴۵۵ تصویر مثبت شناسایی‌شده توسط تسک ۱**
* خروجی: **۷۳ تصویر قابل استفاده برای YOLO**
* کاملاً طبیعی برای دیتاست‌های پزشکی
* دقت بالا و بدون نویز کاذب

---

## 🧠 ۶. تسک ۲ — آشکارسازی سنگ کلیه

### مدل‌های YOLO تست‌شده:

* YOLOv8n/s
* YOLO11n/s/m

### مدل پایه:

* SSD300 (ناموفق — طبق منابع علمی)

---

## ⚙️ ۷. استراتژی آموزش

۱. فاز سریع (۱۰ اپوک) برای مقایسه
۲. فاز نهایی (۵۰ اپوک) برای مدل‌های منتخب
۳. معیارهای ارزیابی:

* Recall
* mAP
* Precision
* F1

---

## 🥇 ۸. نتایج نهایی (۵۰ اپوک)

| مدل         | mAP@50     | Precision  | Recall     |
| ----------- | ---------- | ---------- | ---------- |
| **YOLO11s** | **0.7786** | **0.8367** | **0.7414** |
| YOLOv8n     | 0.7634     | 0.7953     | 0.7015     |

### تحلیل:

* **YOLO11s بهترین مدل از نظر دقت و پایداری**
* **YOLOv8n سریع‌تر و مناسب برای دیپلوی سبک**

---

## 📊 ۹. عملکرد روی تصاویر تسک ۱ (برای سنجش تعمیم)

YOLOv8n کمی بهتر تعمیم می‌دهد
YOLO11s کمی دقیق‌تر است

---

## 🧠 ۱۰. چرا SSD شکست خورد؟

* اشیای بسیار کوچک
* نبود FPN
* انکرهای نامناسب
* کارایی کم در CT پزشکی

---

# 🧾 ۱۱. جمع‌بندی نهایی

✔ پایپ‌لاین کاملاً موفق
✔ برچسب‌زنی دقیق و خودکار
✔ YOLO11s بهترین مدل نهایی
✔ YOLOv8n سبک و قابل اجرا روی دستگاه‌های محدود
✔ نتایج علمی، منطقی و مطابق منابع معتبر

---

## 🔁 ۱۲. اجرای پروژه

```bash
git clone ...
pip install -r requirements.txt
kaggle datasets download ...
yolo train ...
```

---

## 📚 ۱۳. منابع

* Ultralytics YOLOv8
* Ultralytics YOLO11
* YOLO & SSD Papers
* TorchVision
* COCO API
* Kaggle notebooks
* مقالات علمی تشخیص سنگ کلیه
* لینک‌های رسمی Ultralytics و PyTorch

---

## 📬 با من در ارتباط باشید:

راه های ارتباطی:
**Kaggle:**[@sepehrkh](https://www.kaggle.com/sepehrkh)
**GitHub:** [@sepehr-khb](https://github.com/sepehr-khb)
**LinkedIn:** [Sepehr Khalili](https://www.linkedin.com/in/sepehr-khalilib/)

---

### 🔗 منبع چالش
این پروژه با الهام از چالش سنگ کلیه IMT طراحی شده است:
https://github.com/MrezaMomeni/IMT