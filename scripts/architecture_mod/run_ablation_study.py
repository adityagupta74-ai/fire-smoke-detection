import wandb
from ultralytics import YOLO
from cbam_module import register_cbam

register_cbam()  # must run before any YOLO('...yaml') call

# ── Experiment Registry ────────────────────────────────────────────────────────
# Each entry drives one complete training run. Add new architectural variants
# here without touching any other part of the script.
CONFIGS = [
    {
        "wandb_name":   "baseline_uav_run",
        "model_init":   "yolo11n.pt",
        "load_weights": None,           # Pre-trained; no separate load step needed
    },
    {
        "wandb_name":   "cbam_attention_uav_run",
        "model_init":   "yolo11n-custom.yaml",
        "load_weights": "yolo11n.pt",   # Transfer backbone/head weights; CBAM stays random
    },
]

# ── Protected Hyperparameter Constants ────────────────────────────────────────
# Do not edit — manually tuned for fire/smoke domain.
TRAIN_ARGS = {
    # Data & environment
    "data":          r'D:\drone\transfer learning\data\dataset.yaml',
    "epochs":        50,
    "imgsz":         640,
    "seed":          42,
    "deterministic": True,
    "workers":       2,        # 8 workers crashes on Windows (spawn vs fork)

    # Loss gains
    "box":           7.5,
    "cls":           1.0,
    "dfl":           1.5,

    # Regularization & scheduling
    "label_smoothing": 0.01,
    "nbs":             64,
    "cos_lr":          True,

    # Augmentations
    "mosaic":        1.0,
    "mixup":         0.1,
    "copy_paste":    0.1,
    "erasing":       0.1,
    "fliplr":        0.5,
    "flipud":        0.0,
    "close_mosaic":  15,
}


def run_experiment(config: dict) -> None:
    name = config["wandb_name"]
    print(f"\n{'='*60}")
    print(f"Starting run: {name}")
    print(f"{'='*60}")

    try:
        wandb.init(project="drone_fire_experiments", name=name)
        model = YOLO(config["model_init"])
        if config["load_weights"]:
            model.load(config["load_weights"])

        results = model.train(**TRAIN_ARGS)
        print(f"[{name}] Complete — best weights: {results.save_dir}/weights/best.pt")
    except Exception as exc:
        print(f"[{name}] FAILED: {exc}")
    finally:
        wandb.finish()


def main():
    print(f"Ablation study: {len(CONFIGS)} run(s) queued sequentially.")
    for config in CONFIGS:
        run_experiment(config)
    print("\nAll runs complete.")


if __name__ == "__main__":
    main()
