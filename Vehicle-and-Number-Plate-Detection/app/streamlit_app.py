import time
import yaml
import cv2
import numpy as np
import streamlit as st
from ultralytics import YOLO
from pathlib import Path
import sys
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
	sys.path.insert(0, str(PROJECT_ROOT))

from src.ocr_utils import ocr_easyocr, ocr_tesseract


def resolve_device(sel: str) -> str:
	if sel == "auto":
		return "0" if torch.cuda.is_available() else "cpu"
	if sel == "cuda":
		return "0" if torch.cuda.is_available() else "cpu"
	return "cpu"


@st.cache_resource
def load_config():
	with open("configs/config.yaml", "r", encoding="utf-8") as f:
		return yaml.safe_load(f)


@st.cache_resource
def load_model(weights_path: str, device: str = "cpu"):
	model = YOLO(weights_path if Path(weights_path).exists() else "yolov8n.pt")
	return model


def draw_boxes(frame_bgr: np.ndarray, results, cls_names, conf_thres: float):
	for r in results:
		boxes = r.boxes
		for b in boxes:
			conf = float(b.conf[0])
			if conf < conf_thres:
				continue
			xyxy = b.xyxy[0].cpu().numpy().astype(int)
			cls_id = int(b.cls[0]) if b.cls is not None else -1
			label = cls_names[cls_id] if 0 <= cls_id < len(cls_names) else "obj"
			cv2.rectangle(frame_bgr, (xyxy[0], xyxy[1]), (xyxy[2], xyxy[3]), (0,255,0), 2)
			cv2.putText(frame_bgr, f"{label} {conf:.2f}", (xyxy[0], xyxy[1]-6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)
	return frame_bgr


def extract_plate_text(frame_bgr: np.ndarray, results, cls_names, ocr_backend: str, tesseract_path: str):
	ocr_out = []
	for r in results:
		for b in r.boxes:
			cls_id = int(b.cls[0]) if b.cls is not None else -1
			if 0 <= cls_id < len(cls_names) and cls_names[cls_id].lower() in ("license-plate", "number-plate", "plate"):
				xyxy = b.xyxy[0].cpu().numpy().astype(int)
				x1,y1,x2,y2 = xyxy
				crop = frame_bgr[max(y1,0):max(y2,0), max(x1,0):max(x2,0)]
				if crop.size == 0:
					continue
				if ocr_backend == "tesseract":
					text, conf = ocr_tesseract(crop, tesseract_path)
				else:
					text, conf = ocr_easyocr(crop)
				ocr_out.append({"bbox": [int(v) for v in xyxy], "text": text, "conf": float(conf)})
	return ocr_out


def main():
	st.set_page_config(page_title="Vehicle & Plate Detection", layout="wide")
	cfg = load_config()
	st.sidebar.header("Settings")
	weights = st.sidebar.text_input("YOLO Weights", value="runs/detect/exp/weights/best.pt")
	conf_thres = st.sidebar.slider("Confidence", 0.1, 0.9, float(cfg["app"]["confidence_threshold"]))
	sel = st.sidebar.selectbox("Device", ["auto","cpu","cuda"], index=["auto","cpu","cuda"].index(str(cfg["app"]["device"])) )
	device = resolve_device(sel)
	if sel in ("auto","cuda") and device == "cpu":
		st.warning("CUDA not available, falling back to CPU.")
	ocr_backend = st.sidebar.selectbox("OCR", ["easyocr", "tesseract"], index=["easyocr","tesseract"].index(cfg["app"]["ocr"]))

	model = load_model(weights, device=device)
	cls_names = cfg["app"]["classes"]

	tabs = st.tabs(["Image", "Webcam", "About"]) 
	with tabs[0]:
		img_file = st.file_uploader("Upload image", type=["jpg","jpeg","png"]) 
		if img_file is not None:
			file_bytes = np.frombuffer(img_file.read(), np.uint8)
			frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
			start = time.time()
			results = model.predict(source=frame, imgsz=640, conf=conf_thres, iou=cfg["app"]["iou_threshold"], device=device, verbose=False)
			elapsed = (time.time()-start)*1000.0
			annot = draw_boxes(frame.copy(), results, cls_names, conf_thres)
			ocr_out = extract_plate_text(frame, results, cls_names, ocr_backend, cfg["app"]["tesseract_path"]) 
			st.image(cv2.cvtColor(annot, cv2.COLOR_BGR2RGB), caption=f"Processed in {elapsed:.1f} ms")
			if ocr_out:
				st.write({"plates": ocr_out})

	with tabs[1]:
		start_cam = st.checkbox("Start webcam")
		if start_cam:
			cam = cv2.VideoCapture(0)
			stframe = st.empty()
			try:
				while True:
					ret, frame = cam.read()
					if not ret:
						break
					start = time.time()
					results = model.predict(source=frame, imgsz=640, conf=conf_thres, iou=cfg["app"]["iou_threshold"], device=device, verbose=False)
					annot = draw_boxes(frame.copy(), results, cls_names, conf_thres)
					ocr_out = extract_plate_text(frame, results, cls_names, ocr_backend, cfg["app"]["tesseract_path"]) 
					elapsed = (time.time()-start)*1000.0
					cv2.putText(annot, f"{elapsed:.1f} ms", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)
					stframe.image(cv2.cvtColor(annot, cv2.COLOR_BGR2RGB), channels="RGB")
					if ocr_out:
						st.sidebar.write({"plates": ocr_out})
			except KeyboardInterrupt:
				pass
			finally:
				cam.release()

	with tabs[2]:
		st.markdown("This demo uses YOLOv8 for detection and EasyOCR/Tesseract for plate text.")


if __name__ == "__main__":
	main()
