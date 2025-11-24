# 📝 src/data_loader

import os
from ultralytics import YOLO


## 📝 Find Candidate Datasets and Check Them

# Utility: find candidate datasets in /kaggle/input and show YAMLs (YOLO style)

def find_datasets(input_root='/kaggle/input'):
    input_root = Path(input_root)
    datasets = []
    for p in input_root.iterdir():
        if p.is_dir():
            has_yaml = list(p.glob('**/*.yaml')) or list(p.glob('**/*.yml'))
            has_train = (p / 'train').exists() or (p / 'train/images').exists()
            if has_yaml or has_train:
                datasets.append(p)
    return datasets

candidates = find_datasets('/kaggle/input')
print('Candidate datasets:')
for d in candidates:
    print('-', d)
    for y in d.glob('**/*.y*ml'):
        print('  found yaml ->', y)
        try:
            with open(y) as f:
                print('   ->', yaml.safe_load(f))
        except Exception as e:
            print('   -> error reading yaml:', e)


## 📝 Define Directory Paths

# Directory paths

data_root ='/kaggle/input/kidney-stone-images' 

# Define the path to the dataset configuration YAML file
yaml_dir = os.path.join(data_root, 'data.yaml')

# Set the directory path containing training images
train_images = os.path.join(data_root, 'train', 'images')

# Set the directory path containing validation images
valid_images = os.path.join(data_root, 'valid', 'images')

# Set the directory path containing testing images
test_images  = os.path.join(data_root, 'test', 'images')

# Set the directory path containing training labels
train_labels = os.path.join(data_root, 'train', 'labels')

# Set the directory path containing validation labels
valid_labels = os.path.join(data_root, 'valid', 'labels')

# Set the directory path containing testing labels
test_labels  = os.path.join(data_root, 'test', 'labels')  # may be absent in some datasets

# Check sample counts
num_images = len(os.listdir(train_images))
num_labels = len(os.listdir(train_labels))

print(f"🖼️ Number of training images: {num_images}")
print(f"📄 Number of training labels: {num_labels}")


# Dataset Structure Overview

def dataset_info():
    for split in ["train", "valid", "test"]:
        img_path = f"/kaggle/input/kidney-stone-images/{split}/images"
        lbl_path = f"/kaggle/input/kidney-stone-images/{split}/labels"
        n_images = len(glob(os.path.join(img_path, "*.jpg")))
        n_labels = len(glob(os.path.join(lbl_path, "*.txt")))
        print(f"📂 {split.upper()} - Images: {n_images} | Labels: {n_labels}")

dataset_info()

---

## 📝 Visualize Random Images

# Visualize Random Images with YOLO Boxes

def visualize_samples(num_samples=5):
    all_images = glob(os.path.join(train_images, "*.jpg"))
    selected = random.sample(all_images, num_samples)

    for img_path in selected:
        img = cv2.imread(img_path)
        h, w, _ = img.shape
        label_path = img_path.replace("/images/", "/labels/").replace(".jpg", ".txt")

        if os.path.exists(label_path):
            with open(label_path, "r") as f:
                boxes = [line.strip().split() for line in f.readlines()]

            for box in boxes:
                cls, x, y, bw, bh = map(float, box)
                x1, y1 = int((x - bw/2) * w), int((y - bh/2) * h)
                x2, y2 = int((x + bw/2) * w), int((y + bh/2) * h)
                cv2.rectangle(img, (x1, y1), (x2, y2), (0,255,0), 2)
                cv2.putText(img, f"Class {int(cls)}", (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

        plt.figure(figsize=(8, 8))
        plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        plt.axis("off")
        plt.show()

visualize_samples(3)

---

## 📝 SSD-style Data Loader

# SSD-style Dataset Loader (for Comparison)

class SSDDataset(Dataset):
    def __init__(self, image_dir, label_dir, transform=None):
        self.image_dir = image_dir
        self.label_dir = label_dir
        self.transform = transform
        self.images = [f for f in os.listdir(image_dir) if f.endswith(('.jpg', '.png'))]

    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        image_name = self.images[idx]
        image_path = os.path.join(self.image_dir, image_name)
        label_path = os.path.join(self.label_dir, image_name.replace('.jpg', '.txt').replace('.png', '.txt'))
        
        image = cv2.imread(image_path)
        h, w, _ = image.shape
        
        boxes, labels = [], []
        with open(label_path, 'r') as f:
            for line in f:
                cls, x, y, bw, bh = map(float, line.strip().split())
                x1 = (x - bw/2) * w
                y1 = (y - bh/2) * h
                x2 = (x + bw/2) * w
                y2 = (y + bh/2) * h
                boxes.append([x1, y1, x2, y2])
                labels.append(int(cls))
        
        target = {'boxes': torch.tensor(boxes, dtype=torch.float32),
                  'labels': torch.tensor(labels, dtype=torch.int64)}
        
        if self.transform:
            image = self.transform(image)
        return image, target

---

## 📝 Normalization and Data Augmentation

# For YOLO (bbox in 'yolo' format)

train_transforms = A.Compose([
    A.Resize(IMG_SIZE_YOLO, IMG_SIZE_YOLO), # Resize Data
        # Augmentation parameters
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.3),
    A.RandomBrightnessContrast(p=0.3),
    A.HueSaturationValue(p=0.3),
    A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=10, p=0.4),
    A.Normalize(mean=mean, std=std),
    ToTensorV2(),
],
    bbox_params=A.BboxParams(format='yolo', label_fields=['labels'], min_visibility=0.0)
)

valid_transforms = A.Compose([
    A.Resize(IMG_SIZE_YOLO, IMG_SIZE_YOLO),
    A.Normalize(mean=mean, std=std),
    ToTensorV2(),
],
    bbox_params=A.BboxParams(format='yolo', label_fields=['labels'], min_visibility=0.0)
)

# For SSD (bbox in 'pascal_voc' format)

train_transforms_ssd = A.Compose([
    A.Resize(IMG_SIZE_SSD, IMG_SIZE_SSD),
        # Augmentation parameters
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.3),
    A.RandomBrightnessContrast(p=0.3),
    A.HueSaturationValue(p=0.3),
    A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=10, p=0.4),
    A.Normalize(mean=mean, std=std),
    ToTensorV2(),
], bbox_params=A.BboxParams(format='pascal_voc', label_fields=['labels'], min_visibility=0.0))

valid_transforms_ssd = A.Compose([
    A.Resize(IMG_SIZE_SSD, IMG_SIZE_SSD),
    A.Normalize(mean=mean, std=std),
    ToTensorV2(),
], 
bbox_params=A.BboxParams(format='pascal_voc', label_fields=['labels'], min_visibility=0.0))


# 📝 Dataset and DataLoader Definition

# Dataset Definition (YOLO + SSD Compatible)

class KidneyStoneDataset(Dataset):
    def __init__(self, images_dir, labels_dir=None, transforms=None, ssd_format=False):
        # Use pathlib to reliably collect files (avoids glob import issues)
        images_dir = Path(images_dir)
        img_paths = list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.jpeg")) + list(images_dir.glob("*.png"))
        # sort by filename for reproducibility and convert to str paths
        self.images = sorted([str(p) for p in img_paths])
        self.labels_dir = labels_dir
        self.transforms = transforms
        self.ssd_format = ssd_format # If True → boxes are in pascal_voc (xmin,ymin,xmax,ymax)
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_path = self.images[idx]
        image = cv2.imread(img_path)
        if image is None:
            raise FileNotFoundError(f"Could not read image {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w, _ = image.shape

        # Load labels (YOLO format: class x_center y_center width height)
        boxes = []
        labels = []
        if self.labels_dir:
            label_path = os.path.join(self.labels_dir, Path(img_path).stem + ".txt")
            if os.path.exists(label_path):
                with open(label_path, "r") as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) < 5:
                            continue
                        cls, x, y, bw, bh = map(float, parts[:5])
                        # convert normalized YOLO -> pascal_voc absolute coords (SSD format [xmin, ymin, xmax, ymax])
                        if self.ssd_format:
                            xmin = (x - bw/2) * w
                            ymin = (y - bh/2) * h
                            xmax = (x + bw/2) * w
                            ymax = (y + bh/2) * h
                            boxes.append([xmin, ymin, xmax, ymax])
                        else:
                            # keep YOLO normalized (xc, yc, w, h)
                            boxes.append([x, y, bw, bh])
                        labels.append(int(cls))
        # Apply augmentations
            # - Albumentations expects: bboxes = list of tuples/lists and labels list
            # - If no boxes, pass empty lists (bbox_params with min_visibility handles it)
        if self.transforms:
            # When using pascal_voc boxes (absolute), ensure transforms use 'pascal_voc' format.
            transformed = self.transforms(image=image, bboxes=[tuple(b) for b in boxes], labels=labels)
            image = transformed["image"]
            boxes = transformed["bboxes"]
            labels = transformed["labels"]
            
        # Convert boxes to tensors; keep type consistent
            # Note: For SSD we will pass boxes as absolute (xmin,ymin,xmax,ymax) in target dict
        boxes_tensor = torch.tensor(boxes, dtype=torch.float32) if len(boxes)>0 else torch.zeros((0,4), dtype=torch.float32)
        labels_tensor = torch.tensor(labels, dtype=torch.int64) if len(labels)>0 else torch.zeros((0,), dtype=torch.int64)

        target = {"boxes": boxes_tensor, "labels": labels_tensor, "image_id": torch.tensor([idx])}
        return image, target


# define collate_fn function
def collate_fn(batch):
    # batch: list of tuples (image_tensor, target_dict)
    images = [item[0] for item in batch]
    targets = [item[1] for item in batch]
    # stack images (they are tensors C,H,W)
    images = torch.stack(images, dim=0)
    return images, targets

# ==========================
# YOLO DataLoaders
# ==========================

# YOLO Datasets
train_dataset = KidneyStoneDataset(
    images_dir=train_images, 
    labels_dir=train_labels, 
    transforms=train_transforms, 
    ssd_format=False
)
val_dataset = KidneyStoneDataset(
    images_dir=valid_images, 
    labels_dir=valid_labels, 
    transforms=valid_transforms, 
    ssd_format=False
)
test_dataset = KidneyStoneDataset(
    images_dir=test_images,
    labels_dir=None,
    transforms=valid_transforms,
    ssd_format=False
)

# DataLoaders
# BATCH_SIZE = 16
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, collate_fn=collate_fn)
val_loader   = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, collate_fn=collate_fn)
test_loader  = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

print("✅ YOLO DataLoaders ready!")
print("YOLO DataLoader lengths:", len(train_loader),'train &', len(val_loader), 'validation')

# ==========================
# SSD DataLoaders
# ==========================

# SSD Datasets
train_dataset_ssd = KidneyStoneDataset(
    images_dir=train_images,
    labels_dir=train_labels,
    transforms=train_transforms_ssd,
    ssd_format=True
)
val_dataset_ssd = KidneyStoneDataset(
    images_dir=valid_images,
    labels_dir=valid_labels,
    transforms=valid_transforms_ssd,
    ssd_format=True
)
test_dataset_ssd = KidneyStoneDataset(
    images_dir=test_images,
    labels_dir=None,
    transforms=valid_transforms_ssd,
    ssd_format=True
)

# DataLoaders
train_loader_ssd = DataLoader(train_dataset_ssd, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, collate_fn=collate_fn)
val_loader_ssd   = DataLoader(val_dataset_ssd, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, collate_fn=collate_fn)
test_loader_ssd  = DataLoader(test_dataset_ssd, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

print("✅ SSD DataLoaders ready!")
print("SSD DataLoader lengths:", len(train_loader_ssd),'train &', len(val_loader_ssd), 'validation')