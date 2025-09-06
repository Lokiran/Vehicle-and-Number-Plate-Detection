import argparse
import yaml
from pathlib import Path
from ultralytics import YOLO


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument("--data", type=str, required=True)
	parser.add_argument("--epochs", type=int, default=100)
	parser.add_argument("--img", type=int, default=640)
	parser.add_argument("--batch", type=int, default=16)
	parser.add_argument("--model", type=str, default="yolov8n.pt")
	parser.add_argument("--project", type=str, default="runs/detect")
	parser.add_argument("--name", type=str, default="exp")
	parser.add_argument("--device", type=str, default="cpu")
	args = parser.parse_args()

	model = YOLO(args.model)
	model.train(
		data=args.data,
		epochs=args.epochs,
		imgsz=args.img,
		batch=args.batch,
		project=args.project,
		name=args.name,
		device=args.device,
	)

	print("Training complete.")


if __name__ == "__main__":
	main()

