import argparse
import time
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Train YOLO model on ff1280 dataset.")
    parser.add_argument("--weights", type=str, required=True, help="Initial model weights path")
    parser.add_argument("--data", type=str, default="ds_ff1280/data.yaml", help="Dataset YAML path")
    parser.add_argument("--project", type=str, default="runs", help="Project directory")
    parser.add_argument("--name", type=str, default="bench", help="Run name")
    parser.add_argument("--epochs", type=int, default=1, help="Number of epochs")
    parser.add_argument("--batch", type=int, default=4, help="Batch size")
    parser.add_argument("--freeze", type=int, default=10, help="Number of layers to freeze")
    parser.add_argument("--lr0", type=float, default=0.001, help="Initial learning rate")
    parser.add_argument("--fraction", type=float, default=1.0, help="Fraction of dataset to use")
    return parser.parse_args()


def main():
    args = parse_args()

    model = YOLO(args.weights)
    start_time = time.time()

    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=1280,
        batch=args.batch,
        device="cpu",
        workers=2,
        freeze=args.freeze if args.freeze > 0 else None,
        mosaic=0.0,
        scale=0.3,
        fliplr=0.5,
        patience=5,
        lr0=args.lr0,
        optimizer="AdamW",
        fraction=args.fraction,
        plots=False,
        seed=0,
        project=args.project,
        name=args.name,
        exist_ok=True,
    )

    print("WALL", round(time.time() - start_time, 1))


if __name__ == "__main__":
    main()
