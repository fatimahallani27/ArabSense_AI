

from dataclasses import dataclass, asdict
from pathlib import Path
import json
import logging
from typing import Tuple

import numpy as np
from PIL import Image
from ultralytics import YOLO


logger = logging.getLogger(__name__)

OBJECT_CLASSES = {
    0: "Player",
    56: "Chair",
    32: "Ball"
}


@dataclass
class DetectedObject:
    """Represent an object detected in an image."""

    label: str
    confidence: float
    bbox: Tuple[float, float, float, float]
    color: str
    size: str
    position: str

    def __repr__(self) -> str:
        return (
            f"{self.label}("
            f"color={self.color}, "
            f"size={self.size}, "
            f"position={self.position})"
        )

    def to_dict(self) -> dict:
        """Convert the detected object into a dictionary."""
        return asdict(self)


class Player(DetectedObject):
    """Represent a person detected in the basketball images."""
    pass


class Chair(DetectedObject):
    """Represent a chair detected in the images."""
    pass


class Ball(DetectedObject):
    """Represent a sports ball detected in the images."""
    pass


OBJECT_CLASS_TYPES = {
    0: Player,
    56: Chair,
    32: Ball
}


class ImageAnalyzer:
    """Detect objects and extract their visual attributes."""

    def __init__(
        self,
        model_path: str = "yolo11n.pt",
        confidence: float = 0.25
    ):
        self.model_path = model_path
        self.confidence = confidence
        self.model = YOLO(model_path)

    @staticmethod
    def get_object_color(image: Image.Image, bbox: tuple) -> str:
        """Calculate average RGB color inside the bounding box."""

        x1, y1, x2, y2 = map(int, bbox)
        crop = image.crop((x1, y1, x2, y2)).convert("RGB")

        pixels = np.array(crop).reshape(-1, 3)
        average_color = pixels.mean(axis=0).astype(int)

        return "#{:02X}{:02X}{:02X}".format(*average_color)

    @staticmethod
    def get_object_size(
        bbox: tuple,
        image_width: int,
        image_height: int
    ) -> str:
        """Classify object size relative to the image area."""

        x1, y1, x2, y2 = bbox

        object_area = (x2 - x1) * (y2 - y1)
        ratio = object_area / (image_width * image_height)

        if ratio < 0.05:
            return "small"
        elif ratio < 0.20:
            return "medium"
        return "large"

    @staticmethod
    def get_object_position(bbox: tuple, image_width: int) -> str:
        """Determine object position in the image."""

        x1, y1, x2, y2 = bbox
        center_x = (x1 + x2) / 2
        ratio = center_x / image_width

        if ratio < 1 / 3:
            return "left"
        elif ratio < 2 / 3:
            return "center"
        return "right"

    def process(
        self,
        image_folder: Path,
        output_folder: Path
    ) -> list:
        """Detect objects, calculate attributes and save JSON results."""

        image_folder = Path(image_folder)
        output_folder = Path(output_folder)
        output_folder.mkdir(parents=True, exist_ok=True)

        image_paths = sorted(
            p for p in image_folder.iterdir()
            if p.is_file()
            and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        )

        if not image_paths:
            raise FileNotFoundError(
                f"No supported images found in {image_folder}"
            )

        results = self.model.predict(
            source=[str(p) for p in image_paths],
            conf=self.confidence,
            classes=[0, 56, 32],
            save=True,
            project=str(output_folder),
            name="annotated_final",
            exist_ok=True
        )

        all_image_objects = []

        for image_path, result in zip(image_paths, results):
            with Image.open(image_path) as source_image:
                image = source_image.convert("RGB")

            image_width, image_height = image.size
            detected_objects = []

            if result.boxes is not None:
                for box in result.boxes:
                    class_id = int(box.cls.item())

                    if class_id not in OBJECT_CLASS_TYPES:
                        continue

                    bbox = tuple(
                        float(v) for v in box.xyxy[0].tolist()
                    )
                    confidence = float(box.conf.item())

                    obj_class = OBJECT_CLASS_TYPES[class_id]

                    obj = obj_class(
                        label=obj_class.__name__,
                        confidence=confidence,
                        bbox=bbox,
                        color=self.get_object_color(image, bbox),
                        size=self.get_object_size(
                            bbox, image_width, image_height
                        ),
                        position=self.get_object_position(
                            bbox, image_width
                        )
                    )

                    detected_objects.append(obj.to_dict())

            all_image_objects.append({
                "image": image_path.name,
                "objects": detected_objects
            })

        json_path = output_folder / "image_objects.json"

        with open(json_path, "w", encoding="utf-8") as file:
            json.dump(
                all_image_objects,
                file,
                ensure_ascii=False,
                indent=4
            )

        logger.info(
            "Processed %d images and detected %d objects.",
            len(all_image_objects),
            sum(len(item["objects"]) for item in all_image_objects)
        )

        return all_image_objects


def process_images(
    image_folder: Path,
    output_folder: Path,
    model_path: str = "yolo11n.pt"
) -> list:
    """Run image analysis through the pipeline interface."""

    analyzer = ImageAnalyzer(model_path=model_path)

    return analyzer.process(image_folder, output_folder)
