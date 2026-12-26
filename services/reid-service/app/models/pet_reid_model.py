from __future__ import annotations

import torch.nn as nn
import torch
import torch.nn.functional as F
from torchvision.models import resnet50
from torchvision import transforms
from PIL import Image
from app.core.errors import AppError
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.models.model import ModelProfile


_FEATURES = 2048

class PetReIDEnconder(nn.Module):
    def __init__(self, embedding_size):
        super().__init__()
        self.backbone = nn.Sequential(
            *list(resnet50(weights=None).children())[:-1]
        )
        self.embedding = nn.Linear(_FEATURES, embedding_size)

    def forward(self, x):
        features = self.backbone(x)
        features = torch.flatten(features, 1)

        embedding = self.embedding(features)

        return F.normalize(embedding, p=2, dim=1)


def set_transforms(profile: ModelProfile):
    return transforms.Compose([
        transforms.Resize((profile.input_size, profile.input_size)),
        transforms.ToTensor(),
        transforms.Normalize(profile.mean, profile.std),
    ])


class PetSearch:
    def __init__(self, model: PetReIDEnconder, profile: ModelProfile):
        self._device = 'cpu'
        self._profile = profile
        self._model = model
        self._transform = set_transforms(profile) 
        
    
    @classmethod
    def from_dir(cls, profile: ModelProfile) -> "PetSearch":
        path = profile.weights_file

        state = torch.load(
            path,
            map_location="cpu",
            weights_only=True
        )

        if "model_state_dict" in state:
            state = state["model_state_dict"]

        weight = state.get("embedding.weight")
        if weight is None or tuple(weight.shape) != (profile.dimension, _FEATURES):
            raise ValueError("weights do not match profile dimension")

        model = PetReIDEnconder(profile.dimension)
        model.load_state_dict(state, strict=True)
        model.eval()

        return cls(model, profile)


    @torch.inference_mode()
    def embed(self, image: Image):
        tensor = self._transform(image).unsqueeze(0)
        out = self._model(tensor).to(torch.float32)

        if tuple(out.shape) != (1, self._profile.dimension):
            raise AppError(500, "inference_failed")
        
        if not bool(torch.isfinite(out).all()):
            raise AppError(500, "inference_failed")
        
        norm = out.norm(dim=1, keepdim=True)
        
        if not bool((norm > 0).all()) or not bool(torch.isfinite(norm).all()):
            raise AppError(500, "inference_failed")
        
        out = out / norm  # модель уже нормирует; повтор безвреден и гарантирует норму 1
        
        return out[0].tolist()
