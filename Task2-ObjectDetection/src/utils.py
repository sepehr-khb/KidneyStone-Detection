# 📝 src/utils



## 📝 The version
'''
The output should be displayed in this manner: 
- torch: 2.4.0+cu121 cuda: 12.1
- torchvision: 0.19.0+cu121
- CUDA available: True
to ensure everything functions properly and there are no errors in executing the YOLO models.
'''

print("python:", sys.version)
print("torch:", torch.__version__, "cuda:", torch.version.cuda)
print("torchvision:", torchvision.__version__)
print("CUDA available:", torch.cuda.is_available())
print('CUDA devices:', torch.cuda.device_count())
print("ultralytics:", ultralytics.__version__)


import pandas as pd

def load_csv(path):
    return pd.read_csv(path)

def compare_models(csv_path):
    """
    Compare YOLO models based on metrics CSV.
    """
    df = pd.read_csv(csv_path)
    print(df)
    return df

## Checking GPU, RAM, and Swap — PyTorch
!nvidia-smi # Hardware check (nvidia-smi): Information about the Kaggle GPU
!free -h
!df -h /kaggle/working