
import cv2
import numpy as np
import torch


IMAGE_SIZE = 32

IMAGENET_MEAN = torch.tensor(
    [0.485, 0.456, 0.406],
    dtype=torch.float32
).view(3, 1, 1)

IMAGENET_STD = torch.tensor(
    [0.229, 0.224, 0.225],
    dtype=torch.float32
).view(3, 1, 1)


def preprocess_face(face_bgr):

    if face_bgr is None or face_bgr.size == 0:
        raise ValueError("Invalid face crop")

    # Convert OpenCV BGR image to RGB.
    face_rgb = cv2.cvtColor(
        face_bgr,
        cv2.COLOR_BGR2RGB
    )

    height, width = face_rgb.shape[:2]

    if height == 0 or width == 0:
        raise ValueError("Invalid face dimensions")

    # Preserve aspect ratio.
    scale = min(
        IMAGE_SIZE / width,
        IMAGE_SIZE / height
    )

    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))

    # Bilinear resizing.
    resized = cv2.resize(
        face_rgb,
        (new_width, new_height),
        interpolation=cv2.INTER_LINEAR
    )

    # Black padding.
    canvas = np.zeros(
        (IMAGE_SIZE, IMAGE_SIZE, 3),
        dtype=np.uint8
    )

    x_offset = (IMAGE_SIZE - new_width) // 2
    y_offset = (IMAGE_SIZE - new_height) // 2

    canvas[
        y_offset:y_offset + new_height,
        x_offset:x_offset + new_width
    ] = resized

    # Convert to float tensor in [0, 1].
    tensor = torch.from_numpy(
        canvas.copy()
    ).permute(2, 0, 1).float() / 255.0

    # ImageNet normalization.
    tensor = (
        tensor - IMAGENET_MEAN
    ) / IMAGENET_STD

    return tensor


def preprocess_face_batch(face_crops):

    if not face_crops:
        raise ValueError("No face crops provided")

    tensors = [
        preprocess_face(face)
        for face in face_crops
    ]

    return torch.stack(tensors)
