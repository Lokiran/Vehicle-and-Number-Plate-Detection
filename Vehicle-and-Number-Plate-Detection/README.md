## Vehicle and Number Plate Detection (YOLO + OCR) - Local Streamlit App

### Quickstart

1) Create venv and install deps
```bash
python -m venv .venv && .venv\\Scripts\\activate
pip install -r requirements.txt
```

2) Download/prepare dataset
```bash
python scripts/download_data.py --drive_id 1N7d9U6LI_Oh2qZA80SSrfZCqgidMRDIi --out data/raw
```

3) Train YOLOv8
```bash
python src/train_yolo.py --data data/processed/data.yaml --epochs 100 --img 640 --model yolov8n.pt
```

4) Evaluate
```bash
python src/eval_yolo.py --weights runs/detect/exp/weights/best.pt --data data/processed/data.yaml
```

5) Run Streamlit app
```bash
streamlit run app/streamlit_app.py
```

### Notes
- OCR uses EasyOCR by default. Enable Tesseract by installing it on Windows and setting its path in `configs/config.yaml`.
- For GPU training, install CUDA-enabled PyTorch beforehand so `ultralytics` uses it.
- Logs and results are saved under `runs/`.

