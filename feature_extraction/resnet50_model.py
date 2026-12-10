
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50


PROJECT_ROOT = Path(__file__).resolve().parent.parent

CHECKPOINT_PATH = (
    PROJECT_ROOT / "models" / "resnet50_2048_best.pth"
)


class ResNet50Embedding(nn.Module):

    def __init__(self):
        super().__init__()

        self.backbone = resnet50(weights=None)

        self.backbone.conv1.stride = (1, 1)
        self.backbone.maxpool = nn.Identity()
        self.backbone.fc = nn.Identity()

    def forward(self, images):

        embeddings = self.backbone(images)

        return F.normalize(
            embeddings,
            p=2,
            dim=1
        )


def load_resnet50(
    checkpoint_path=CHECKPOINT_PATH,
    device=None
):

    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    if device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    model = ResNet50Embedding()

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    if checkpoint.get("embedding_size") != 2048:
        raise ValueError("Unexpected embedding size")

    if checkpoint.get("architecture") != "resnet50":
        raise ValueError("Unexpected model architecture")

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    del checkpoint

    model = model.to(device)
    model.eval()

    return model, device


def extract_embeddings(model, batch, device):

    batch = batch.to(
        device,
        non_blocking=True
    )

    with torch.inference_mode():

        embeddings = model(batch)

    return embeddings
