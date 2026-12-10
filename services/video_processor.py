from pathlib import Path
import uuid

import cv2
import torch
import torch.nn.functional as F

from preprocessing.face_preprocessor import preprocess_face_batch
from feature_extraction.resnet50_model import extract_embeddings


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "static" / "results"


def process_video(
    video_path,
    query_embedding,
    detector,
    embedding_model,
    device,
    top_k=10
):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    run_id = uuid.uuid4().hex[:12]
    output_dir = RESULTS_DIR / run_id
    output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise ValueError("Could not open CCTV video")

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 25.0

    frame_interval = max(1, round(fps))

    results = []
    frame_index = 0
    candidate_index = 0
    sampled_frames = 0

    query_embedding = query_embedding.to(device)

    try:
        while True:
            success, frame = cap.read()

            if not success:
                break

            if frame_index % frame_interval == 0:
                sampled_frames += 1
                timestamp = frame_index / fps

                detections = detector.detect(frame)

                if detections:
                    face_crops = [
                        detection["face"]
                        for detection in detections
                    ]

                    face_batch = preprocess_face_batch(face_crops)

                    embeddings = extract_embeddings(
                        embedding_model,
                        face_batch,
                        device
                    )

                    similarities = F.cosine_similarity(
                        embeddings,
                        query_embedding.expand_as(embeddings),
                        dim=1
                    ).detach().cpu().tolist()

                    # Draw all detected faces and their scores
                    # on the original CCTV frame.
                    annotated_frame = frame.copy()

                    for detection, similarity in zip(
                        detections, similarities
                    ):
                        candidate_index += 1

                        x1, y1, x2, y2 = detection["bbox"]



                        results.append({
                            "timestamp": round(timestamp, 2),
                            "similarity": round(float(similarity), 6),
                            "similarity_percent": round(
                                float(similarity) * 100, 2
                            ),
                            "detector_confidence": round(
                                detection["confidence"], 4
                            ),
                            "frame_index": frame_index,
                            "candidate_index": candidate_index,
                            "frame": annotated_frame.copy()
                        })

            frame_index += 1

    finally:
        cap.release()

    # Rank all detected faces, then save only the best full frames.
    results.sort(
        key=lambda item: item["similarity"],
        reverse=True
    )

    best_results = results[:top_k]

    # Reuse a single saved frame if multiple candidates came from
    # the same CCTV frame.
    saved_frames = {}

    for result in best_results:
        index = result["frame_index"]

        if index not in saved_frames:
            frame_name = f"frame_{index:08d}.jpg"

            cv2.imwrite(
                str(output_dir / frame_name),
                result["frame"]
            )

            saved_frames[index] = (
                f"/static/results/{run_id}/{frame_name}"
            )

        result["frame_image"] = saved_frames[index]
        del result["frame"]

    return {
        "run_id": run_id,
        "video_fps": fps,
        "sampled_frame_interval_seconds": 1,
        "frames_processed": sampled_frames,
        "faces_compared": candidate_index,
        "results": best_results
    }
