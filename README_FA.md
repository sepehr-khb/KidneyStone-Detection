
# 🩺 پروژه تشخیص سنگ کلیه — پایپ‌لاین دو مرحله‌ای هوش مصنوعی

**(مرحله ۱: طبقه‌بندی → مرحله ۲: تشخیص شیء با YOLO)**

این مخزن شامل یک پروژهٔ کامل و حرفه‌ای AI در حوزهٔ تصاویر پزشکی است که برای تشخیص سنگ کلیه از روی تصاویر CT طراحی شده است.
پروژه از **دو تسک مستقل اما مرتبط** تشکیل شده:

* **تسک ۱ — طبقه‌بندی:** تشخیص وجود یا عدم وجود سنگ
* **تسک ۲ — تشخیص شیء:** مشخص‌کردن موقعیت دقیق سنگ با YOLO

هر تسک دارای README اختصاصی، کدهای جدا، نتایج و دفترچه‌های نوت‌بوک خود است.

---

## 📁 ساختار پروژه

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

هر بخش شامل مستندسازی کامل، نوت‌بوک‌های آموزشی، کدهای ماژولار و نتایج قابل بازتولید است.

---

## 🧩 خلاصهٔ تسک‌ها

### 🔵 **تسک ۱ — طبقه‌بندی سنگ کلیه**

لینک کگل:
[https://www.kaggle.com/code/sepehrkh/task1-kidney-stone-classification-recall-99-8](https://www.kaggle.com/code/sepehrkh/task1-kidney-stone-classification-recall-99-8)

* مدل با Recall بسیار بالا (تقریباً **۹۹.۸٪**)
* عدم از دست‌رفتن موارد مثبت
* خروجی‌های این مرحله برای تولید **برچسب‌های شبه‌واقعی (Pseudo-Labels)** در تسک ۲ استفاده شد

---

### 🟠 **تسک ۲ — تشخیص سنگ کلیه با YOLO**

لینک کگل:
[https://www.kaggle.com/code/sepehrkh/task-2-kidney-stone-detection-using-yolos-ssd](https://www.kaggle.com/code/sepehrkh/task-2-kidney-stone-detection-using-yolos-ssd)

* ارزیابی YOLOv8 و YOLO11
* استفاده از SSD به‌عنوان مدل پایه تحقیقاتی
* استفاده از pseudo-labelهای تولید شده از تسک ۱
* بهترین مدل نهایی: **YOLO11s** با mAP50 حدود **۰.۷۸**
* مدل سبک و سریع: **YOLOv8n**

جزئیات کامل نتایج در README مخصوص تسک ۲ آمده است.

---

## 🔗 منبع الهام

این پروژه در ابتدا از چالش IMT Kidney Stone Challenge الهام گرفته است:
[https://github.com/MrezaMomeni/IMT](https://github.com/MrezaMomeni/IMT)

---

## 🎯 هدف اصلی پروژه

* ارائهٔ یک پایپ‌لاین واقعی و استاندارد برای کاربردهای پزشکی
* نمایش توانایی ساخت سیستم‌های چندمرحله‌ای (Classification → Detection)
* تولید یک پروژهٔ قوی برای رزومه و کاربردهای عملی
* رمزگشایی دقیق از داده‌ها و تحلیل نتیجهٔ مدل‌های مدرن YOLO

---

## 📌 نکات

* دیتاست خام و وزن مدل‌ها به دلیل حجم زیاد در مخزن قرار نمی‌گیرند
* همهٔ نتایج، نمودارها و CSV ها در پوشه‌های هر تسک موجود هستند
* نحوهٔ اجرا و آموزش در README هر تسک به‌صورت کامل توضیح داده شده است

---

## 📄 لایسنس

MIT License (یا لایسنس دلخواه شما)

---

---

## 📬 با من در ارتباط باشید:

راه های ارتباطی:
**Kaggle:**[@sepehrkh](https://www.kaggle.com/sepehrkh)
**GitHub:** [@sepehr-khb](https://github.com/sepehr-khb)
**LinkedIn:** [Sepehr Khalili](https://www.linkedin.com/in/sepehr-khalilib/)
