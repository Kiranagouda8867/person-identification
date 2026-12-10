import torch

from preprocessing.face_preprocessor import preprocess_face_batch
from feature_extraction.resnet50_model import extract_embeddings


def extract_query_embedding(
    image_bgr,
    detector,
    embedding_model,
    device
):
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Invalid query image")

    detections = detector.detect(image_bgr)

    if not detections:
        raise ValueError("No face detected in the query image")

    # Select the largest detected face.
    best_detection = max(
        detections,
        key=lambda item: (
            (item["bbox"][2] - item["bbox"][0]) *
            (item["bbox"][3] - item["bbox"][1])
        )
    )

    face_batch = preprocess_face_batch([
        best_detection["face"]
    ])

    embedding = extract_embeddings(
        embedding_model,
        face_batch,
        device
    )

    return {
        "embedding": embedding,
        "face": best_detection["face"],
        "bbox": best_detection["bbox"],
        "confidence": best_detection["confidence"]
    }
