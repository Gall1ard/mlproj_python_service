from dataclasses import dataclass
from PIL import Image
from pathlib import Path
from app.models.pet_reid_model import PetSearch


@dataclass
class ModelProfile:
    name: str
    dimension: int
    input_size: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    weights_file: Path


def load_embedder(config=None) -> PetSearch:
    from app.core.config import load_config

    config = config or load_config()
    profile = ModelProfile(
        name=config.emb_model_name,
        dimension=config.emb_dimension,
        input_size=224,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
        weights_file=config.emb_model_path,
    )
    return PetSearch.from_dir(profile)
