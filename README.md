# PaddleOCR Workbench

Local OCR workbench built with Flask and PaddleOCR for extracting text from images and PDFs.

## What It Does

- Upload images or PDFs in the browser
- Run OCR with language selection for Traditional Chinese, Simplified Chinese, English, or auto
- Preview intermediate OCR pipeline steps
- Export cleaned or annotated Markdown output
- Inspect OCR confidence and GPU status

## Project Scope

This project is designed as a local tool for experimentation and document processing on a developer machine.

- It is not production-hardened
- It does not include authentication, persistence, or deployment config
- It processes uploaded files in temporary local files during each request

## Requirements

- Python 3.11 or newer
- A working PaddlePaddle installation
- `PyMuPDF` for PDF support

Important:

- `paddleocr` is listed in `requirements.txt`
- PaddlePaddle installation depends on whether you want CPU or GPU support
- Install the correct PaddlePaddle package for your machine before starting the app

## Setup

1. Create and activate a virtual environment.
2. Install PaddlePaddle for your platform.
3. Install project dependencies:

```bash
pip install -r requirements.txt
```

## Run Locally

Default settings are chosen to be public-repo-friendly:

- `OCR_DEVICE=cpu`
- `FLASK_HOST=127.0.0.1`
- `FLASK_PORT=8000`
- `FLASK_DEBUG=false`

Start the app:

```bash
python app.py
```

Then open:

```text
http://127.0.0.1:8000
```

If you want GPU OCR:

```bash
set OCR_DEVICE=gpu:0
python app.py
```

If you want the server reachable from your local network:

```bash
set FLASK_HOST=0.0.0.0
python app.py
```

## API

The frontend uses these endpoints:

- `POST /api/ocr`
- `POST /api/markdown`
- `GET /api/gpu-status`

## Privacy Notes

- Uploaded files are processed locally by the Flask app
- Temporary files are removed after each request finishes
- Do not commit private sample documents or OCR outputs into the repository

## Known Limitations

- PDF support requires `PyMuPDF`
- GPU status reporting depends on `nvidia-smi`
- OCR quality depends heavily on image quality and the installed Paddle models
- Large PDFs may take time and consume significant memory

## Suggested Repo Hygiene

Before each public push, check for:

- private sample images or PDFs
- generated cache files such as `__pycache__`
- local editor settings
- debug-only scripts

## License

No license has been added yet. If you want others to reuse this code, add a license such as MIT.
