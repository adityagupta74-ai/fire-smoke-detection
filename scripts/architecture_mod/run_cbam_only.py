"""One-shot script to run only the CBAM experiment (baseline already complete)."""
import wandb
from ultralytics import YOLO
from cbam_module import register_cbam

register_cbam()

TRAIN_ARGS = {
    "data":            r'D:\drone\transfer learning\data\dataset.yaml',
    "epochs":          50,
    "imgsz":           640,
    "seed":            42,
    "deterministic":   True,
    "workers":         2,
    "box":             7.5,
    "cls":             1.0,
    "dfl":             1.5,
    "label_smoothing": 0.01,
    "nbs":             64,
    "cos_lr":          True,
    "mosaic":          1.0,
    "mixup":           0.1,
    "copy_paste":      0.1,
    "erasing":         0.1,
    "fliplr":          0.5,
    "flipud":          0.0,
    "close_mosaic":    15,
}


def main():
    try:
        wandb.init(project="drone_fire_experiments", name="cbam_attention_uav_run")
        model = YOLO("yolo11n-custom.yaml")
        model.load("yolo11n.pt")
        results = model.train(**TRAIN_ARGS)
        print(f"Complete — best weights: {results.save_dir}/weights/best.pt")
    except Exception as exc:
        print(f"FAILED: {exc}")
    finally:
        wandb.finish()


if __name__ == "__main__":
    main()
