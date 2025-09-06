import argparse
import os
import gdown
from pathlib import Path


def download_from_drive(file_id: str, output_dir: str) -> str:
	Path(output_dir).mkdir(parents=True, exist_ok=True)
	url = f"https://drive.google.com/uc?id={file_id}"
	out = os.path.join(output_dir, f"gdrive_{file_id}.zip")
	gdown.download(url, out, quiet=False)
	return out


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument("--drive_id", type=str, required=True, help="Google Drive file id")
	parser.add_argument("--out", type=str, default="data/raw", help="Output directory")
	args = parser.parse_args()

	zip_path = download_from_drive(args.drive_id, args.out)
	print(f"Downloaded: {zip_path}")


if __name__ == "__main__":
	main()

