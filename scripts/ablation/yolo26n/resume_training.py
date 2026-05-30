from ultralytics import YOLO

def main():
    print("Resuming YOLO26n training from last checkpoint (epoch 139/250)...")

    # Load the last checkpoint — contains model weights, optimizer state, and epoch number
    model = YOLO(r'D:\yolo_foreset_fire_detection\train\yolo_26n\unified_02_ablation\weights\last.pt')

    # Resume training — all hyperparameters are stored inside last.pt
    results = model.train(resume=True)

    print("Training finished!")
    print(f"Best weights: {results.save_dir}/weights/best.pt")

if __name__ == '__main__':
    main()
