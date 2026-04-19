from __future__ import annotations

from typing import List, Sequence, Union

import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import (
    MobileNet_V2_Weights,
    ResNet18_Weights,
    mobilenet_v2,
    resnet18,
)

from .common import ImageInput, detect_device, load_pil_rgb


class FeatureExtractor:
    def __init__(
        self,
        backbone: str = "resnet18",
        device: Union[str, torch.device, None] = None,
        image_size: int = 224,
    ) -> None:
        self.backbone = backbone.lower()
        self.device = torch.device(device) if device is not None else detect_device()
        self.image_size = image_size
        self.model, self.feature_dim = self._build_backbone(self.backbone)
        self.model.to(self.device)
        self.model.eval()

        for param in self.model.parameters():
            param.requires_grad = False

        self.transform = transforms.Compose(
            [
                transforms.Resize((self.image_size, self.image_size)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )

    def _build_backbone(self, backbone: str) -> tuple[nn.Module, int]:
        if backbone == "resnet18":
            model = resnet18(weights=ResNet18_Weights.DEFAULT)
            feature_dim = model.fc.in_features
            model.fc = nn.Identity()
            return model, feature_dim

        if backbone == "mobilenet_v2":
            model = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)
            feature_dim = model.last_channel
            model.classifier = nn.Identity()
            return model, feature_dim

        raise ValueError(f"Unsupported backbone: {backbone}")

    def extract_features(
        self,
        images: Sequence[ImageInput],
        batch_size: int = 8,
    ) -> np.ndarray:
        if not images:
            raise ValueError("images cannot be empty.")

        tensor_list: List[torch.Tensor] = []
        for image in images:
            pil_image = load_pil_rgb(image)
            tensor_list.append(self.transform(pil_image))

        features: List[np.ndarray] = []
        self.model.eval()
        with torch.no_grad():
            for start in range(0, len(tensor_list), batch_size):
                batch_tensors = tensor_list[start : start + batch_size]
                batch = torch.stack(batch_tensors, dim=0).to(self.device)
                batch_features = self.model(batch)
                batch_features = torch.flatten(batch_features, start_dim=1)
                features.append(batch_features.cpu().numpy().astype(np.float32))

        return np.concatenate(features, axis=0)

    def extract_feature(self, image: ImageInput) -> np.ndarray:
        return self.extract_features([image])[0]
