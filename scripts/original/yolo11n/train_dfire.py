import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"

from ultralytics import YOLO
import torch

if __name__ == '__main__':
    device = 0 if torch.cuda.is_available() else 'cpu'
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    print(f"Using device: {device}")

    model = YOLO("yolo11n.pt")

    model.train(
        data=r"D:\yolo_foreset_fire_detection\train\yolo_26n_dfire\conf.yaml",
        epochs=200,
        imgsz=640,
        batch=32,           # 4x bigger batch — 640px uses ~4x less VRAM than 1280px
        patience=20,
        device=device,
        workers=8,           # Fastest on Windows — avoids spawn overhead
        cache=False,         # Normal disk-based loading
        cos_lr=True,
        amp=True,            # Mixed precision — ~30% faster training
        seed=42,
        project=r"D:\yolo_foreset_fire_detection\train\yolo_v11n_dfire",
        name="dfire_baseline",
        exist_ok=True,
    )
