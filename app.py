from flask import Flask, render_template, request, jsonify
from pathlib import Path
import tempfile
import os
import time

import cv2
import numpy as np
import torch

from services.retinaface_service import RetinaFaceDetector
from feature_extraction.resnet50_model import load_resnet50
from services.image_search import extract_query_embedding
from services.video_processor import process_video


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Loading RetinaFace...")
detector = RetinaFaceDetector(device=DEVICE)

print("Loading ResNet50...")
embedding_model, DEVICE = load_resnet50(device=DEVICE)

print("GPU device:", DEVICE)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/status")
def status():
    return jsonify({
        "status": "Running",
        "device": str(DEVICE),
        "gpu": (
            torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else "Unavailable"
        ),
        "pytorch": torch.__version__,
        "cuda": torch.version.cuda
    })


@app.route("/api/video-info", methods=["POST"])
def video_info():
    video = request.files.get("video")

    if not video or not video.filename:
        return jsonify({"error": "Upload a video"}), 400

    video_path = None
    cap = None

    try:
        suffix = Path(video.filename).suffix or ".mp4"

        with tempfile.NamedTemporaryFile(
            suffix=suffix, delete=False
        ) as temp:
            video_path = temp.name

        video.save(video_path)
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            return jsonify({"error": "Invalid video"}), 400

        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        return jsonify({
            "fps": fps,
            "total_frames": total_frames,
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "duration": total_frames / fps if fps > 0 else None
        })

    finally:
        if cap is not None:
            cap.release()

        if video_path and os.path.exists(video_path):
            os.remove(video_path)


@app.route("/api/search", methods=["POST"])
def search():
    query_file = request.files.get("query_image")
    video_file = request.files.get("video")

    if not query_file or not query_file.filename:
        return jsonify({"error": "Upload a query image"}), 400

    if not video_file or not video_file.filename:
        return jsonify({"error": "Upload a CCTV video"}), 400

    start_time = time.perf_counter()
    video_path = None

    try:
        image_bytes = query_file.read()

        query_image = cv2.imdecode(
            np.frombuffer(image_bytes, dtype=np.uint8),
            cv2.IMREAD_COLOR
        )

        if query_image is None:
            return jsonify({"error": "Invalid query image"}), 400

        query_result = extract_query_embedding(
            query_image,
            detector,
            embedding_model,
            DEVICE
        )

        suffix = Path(video_file.filename).suffix or ".mp4"

        with tempfile.NamedTemporaryFile(
            suffix=suffix, delete=False
        ) as temp:
            video_path = temp.name

        video_file.save(video_path)

        top_k = request.form.get("top_k", 10, type=int)
        top_k = max(1, min(top_k, 50))

        video_results = process_video(
            video_path=video_path,
            query_embedding=query_result["embedding"],
            detector=detector,
            embedding_model=embedding_model,
            device=DEVICE,
            top_k=top_k
        )

        return jsonify({
            "status": "success",
            "query_face": {
                "confidence": round(query_result["confidence"], 4),
                "bbox": query_result["bbox"]
            },
            "processing_time": round(
                time.perf_counter() - start_time, 2
            ),
            **video_results
        })

    except Exception as error:
        app.logger.exception("Face search failed")
        return jsonify({"error": str(error)}), 500

    finally:
        if video_path and os.path.exists(video_path):
            os.remove(video_path)


if __name__ == "__main__":
    print("Starting Missing Person Identification System")
    app.run(host="0.0.0.0", port=5000, debug=False)
