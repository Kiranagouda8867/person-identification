from pathlib import Path
import sys

import cv2
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RETINAFACE_ROOT = PROJECT_ROOT / "detection" / "retinaface"

if str(RETINAFACE_ROOT) not in sys.path:
    sys.path.insert(0, str(RETINAFACE_ROOT))

from data import cfg_mnet
from models.retinaface import RetinaFace
from layers.functions.prior_box import PriorBox
from utils.box_utils import decode


CHECKPOINT_PATH = (
    PROJECT_ROOT / "models" / "face_detector" / "mobilenet0.25_Final.pth"
)


class RetinaFaceDetector:

    def __init__(self, device=None, confidence_threshold=0.90):
        if device is None:
            device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )

        self.device = torch.device(device)
        self.confidence_threshold = confidence_threshold

        if not CHECKPOINT_PATH.exists():
            raise FileNotFoundError(
                f"RetinaFace checkpoint not found: {CHECKPOINT_PATH}"
            )

        config = cfg_mnet.copy()
        config["pretrain"] = False

        self.model = RetinaFace(cfg=config, phase="test")

        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location="cpu",
            weights_only=True
        )

        if "state_dict" in checkpoint:
            checkpoint = checkpoint["state_dict"]

        cleaned_checkpoint = {
            key.replace("module.", "", 1): value
            for key, value in checkpoint.items()
        }

        self.model.load_state_dict(cleaned_checkpoint, strict=True)

        self.model = self.model.to(self.device)
        self.model.eval()

        print("RetinaFace loaded on:", self.device)

    def detect(self, image_bgr):

        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("Invalid input image")

        image = np.float32(image_bgr)
        height, width = image.shape[:2]

        image -= (104, 117, 123)

        image_tensor = torch.from_numpy(
            image.transpose(2, 0, 1)
        ).unsqueeze(0)

        image_tensor = image_tensor.to(self.device)

        with torch.inference_mode():
            loc, conf, _ = self.model(image_tensor)

        prior_box = PriorBox(
            cfg_mnet,
            image_size=(height, width)
        )

        priors = prior_box.forward().to(self.device)

        boxes = decode(
            loc.squeeze(0),
            priors,
            cfg_mnet["variance"]
        )

        boxes = boxes * torch.tensor(
            [width, height, width, height],
            device=self.device
        )

        scores = conf.squeeze(0)[:, 1]

        selected = scores >= self.confidence_threshold

        boxes = boxes[selected]
        scores = scores[selected]

        if boxes.numel() == 0:
            return []

        boxes = boxes.detach().cpu().numpy()
        scores = scores.detach().cpu().numpy()

        from utils.nms.py_cpu_nms import py_cpu_nms

        detections = np.hstack(
            (boxes, scores[:, np.newaxis])
        ).astype(np.float32)

        keep = py_cpu_nms(
            detections,
            0.4
        )

        results = []

        for index in keep:
            x1, y1, x2, y2, score = detections[index]

            x1 = max(0, int(x1))
            y1 = max(0, int(y1))
            x2 = min(width, int(x2))
            y2 = min(height, int(y2))

            if x2 <= x1 or y2 <= y1:
                continue

            face = image_bgr[y1:y2, x1:x2].copy()

            results.append({
                "bbox": (x1, y1, x2, y2),
                "confidence": float(score),
                "face": face
            })

        return results
