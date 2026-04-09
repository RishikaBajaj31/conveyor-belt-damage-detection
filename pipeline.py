import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps
from scipy import ndimage


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
DEFAULT_CONFIG_PATH = Path("model_weights/heuristic_config.json")


@dataclass(frozen=True)
class Detection:
    bbox: tuple[int, int, int, int]
    score: float
    label: str


def load_config(config_path: Path) -> dict:
    if config_path.exists():
        return json.loads(config_path.read_text())

    return {
        "max_side": 1600,
        "min_score": 0.15,
        "max_detections": 12,
        "blur_radius_dark": 7,
        "blur_radius_bright": 5,
        "edge_width_ratio": 0.012,
        "edge_width_min": 18,
        "scratch_percentile": 98.6,
        "edge_percentile": 95.5,
        "scratch_min_pixels_ratio": 0.00006,
        "edge_min_pixels_ratio": 0.00006,
        "scratch_min_pixels_floor": 160,
        "edge_min_pixels_floor": 160,
        "scratch_score_scale": 2300.0,
        "edge_score_scale": 2800.0,
        "merge_iou_threshold": 0.35,
        "scratch_max_aspect_ratio": 30.0,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect conveyor belt damage and write annotated images plus JSON outputs."
    )
    parser.add_argument("--image_dir", required=True, help="Path to a folder containing images.")
    parser.add_argument("--output_dir", required=True, help="Folder where results will be saved.")
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help="Path to a JSON config produced by train.py.",
    )
    parser.add_argument(
        "--max_side",
        type=int,
        default=None,
        help="Resize the longest image side to this value for faster detection. 0 disables resizing.",
    )
    parser.add_argument(
        "--min_score",
        type=float,
        default=None,
        help="Discard detections below this confidence-like heuristic score.",
    )
    parser.add_argument(
        "--max_detections",
        type=int,
        default=None,
        help="Maximum detections to keep per image after filtering.",
    )
    parser.add_argument(
        "--sample_limit",
        type=int,
        default=0,
        help="If set, only process the first N images for quick iteration.",
    )
    return parser.parse_args()


def iter_images(image_dir: Path) -> list[Path]:
    return sorted(
        [path for path in image_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS]
    )


def guess_label_dir(image_dir: Path) -> Path | None:
    direct = image_dir.parent / "labels"
    if direct.exists():
        return direct

    if image_dir.name.lower() == "images":
        sibling = image_dir.with_name("labels")
        if sibling.exists():
            return sibling

    return None


def parse_yolo_polygon(label_path: Path, width: int, height: int) -> np.ndarray | None:
    if not label_path.exists():
        return None

    lines = [line.strip() for line in label_path.read_text().splitlines() if line.strip()]
    if not lines:
        return None

    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)

    for line in lines:
        values = line.split()
        if len(values) < 7:
            continue

        coords = list(map(float, values[1:]))
        points: list[tuple[int, int]] = []
        for i in range(0, len(coords) - 1, 2):
            x = int(round(coords[i] * (width - 1)))
            y = int(round(coords[i + 1] * (height - 1)))
            points.append((x, y))

        if len(points) >= 3:
            draw.polygon(points, fill=255)

    mask_array = np.array(mask, dtype=bool)
    return mask_array if mask_array.any() else None


def fallback_roi_mask(image: np.ndarray) -> np.ndarray:
    gray = image.mean(axis=2).astype(np.float32)
    dark = gray < np.percentile(gray, 65)
    dark = ndimage.binary_fill_holes(dark)
    dark = ndimage.binary_opening(dark, structure=np.ones((9, 9), dtype=bool))
    dark = ndimage.binary_closing(dark, structure=np.ones((15, 15), dtype=bool))

    labeled, count = ndimage.label(dark)
    if count == 0:
        return np.ones(gray.shape, dtype=bool)

    sizes = ndimage.sum(dark, labeled, range(1, count + 1))
    largest_id = int(np.argmax(sizes)) + 1
    return labeled == largest_id


def build_edge_band(mask: np.ndarray, edge_width: int) -> np.ndarray:
    eroded = ndimage.binary_erosion(mask, structure=np.ones((edge_width, edge_width), dtype=bool))
    return mask & ~eroded


def dilate_bbox(bbox: tuple[int, int, int, int], padding: int, width: int, height: int) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = bbox
    return (
        max(0, x0 - padding),
        max(0, y0 - padding),
        min(width - 1, x1 + padding),
        min(height - 1, y1 + padding),
    )


def component_boxes(
    binary_mask: np.ndarray,
    min_pixels: int,
    width: int,
    height: int,
    label: str,
    score_scale: float,
    max_aspect_ratio: float | None = None,
) -> list[Detection]:
    labeled, count = ndimage.label(binary_mask)
    detections: list[Detection] = []

    if count == 0:
        return detections

    slices = ndimage.find_objects(labeled)
    for component_id, slc in enumerate(slices, start=1):
        if slc is None:
            continue

        component = labeled[slc] == component_id
        pixels = int(component.sum())
        if pixels < min_pixels:
            continue

        y0, y1 = slc[0].start, slc[0].stop - 1
        x0, x1 = slc[1].start, slc[1].stop - 1
        bw = max(1, x1 - x0 + 1)
        bh = max(1, y1 - y0 + 1)
        aspect_ratio = max(bw / bh, bh / bw)

        if max_aspect_ratio is not None and aspect_ratio > max_aspect_ratio:
            continue

        bbox = dilate_bbox((x0, y0, x1, y1), padding=8, width=width, height=height)
        score = min(1.0, pixels / score_scale)
        detections.append(Detection(bbox=bbox, score=score, label=label))

    return detections


def merge_boxes(detections: list[Detection], iou_threshold: float = 0.35) -> list[Detection]:
    detections = sorted(detections, key=lambda det: det.score, reverse=True)
    kept: list[Detection] = []

    for det in detections:
        should_merge = False
        for idx, kept_det in enumerate(kept):
            if iou(det.bbox, kept_det.bbox) >= iou_threshold:
                merged_bbox = union_bbox(det.bbox, kept_det.bbox)
                merged_score = max(det.score, kept_det.score)
                merged_label = kept_det.label if kept_det.score >= det.score else det.label
                kept[idx] = Detection(bbox=merged_bbox, score=merged_score, label=merged_label)
                should_merge = True
                break
        if not should_merge:
            kept.append(det)

    return kept


def iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
    ax0, ay0, ax1, ay1 = box_a
    bx0, by0, bx1, by1 = box_b
    inter_x0 = max(ax0, bx0)
    inter_y0 = max(ay0, by0)
    inter_x1 = min(ax1, bx1)
    inter_y1 = min(ay1, by1)

    if inter_x1 < inter_x0 or inter_y1 < inter_y0:
        return 0.0

    inter_area = (inter_x1 - inter_x0 + 1) * (inter_y1 - inter_y0 + 1)
    area_a = (ax1 - ax0 + 1) * (ay1 - ay0 + 1)
    area_b = (bx1 - bx0 + 1) * (by1 - by0 + 1)
    return inter_area / (area_a + area_b - inter_area)


def union_bbox(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    return (
        min(box_a[0], box_b[0]),
        min(box_a[1], box_b[1]),
        max(box_a[2], box_b[2]),
        max(box_a[3], box_b[3]),
    )


def filter_detections(
    detections: list[Detection],
    min_score: float,
    max_count: int,
) -> list[Detection]:
    detections = [det for det in detections if det.score >= min_score]
    return sorted(detections, key=lambda det: det.score, reverse=True)[:max_count]


def detect_damage(image: np.ndarray, belt_mask: np.ndarray, config: dict) -> list[Detection]:
    height, width = belt_mask.shape
    gray = image.mean(axis=2).astype(np.float32)

    belt_pixels = gray[belt_mask]
    if belt_pixels.size == 0:
        return []

    brightness = float(belt_pixels.mean())
    blur_radius = config["blur_radius_dark"] if brightness < 105 else config["blur_radius_bright"]
    edge_width = max(config["edge_width_min"], int(min(height, width) * config["edge_width_ratio"]))

    gray_img = Image.fromarray(gray.clip(0, 255).astype(np.uint8))
    equalized = np.array(ImageOps.equalize(gray_img), dtype=np.float32)
    blurred = np.array(gray_img.filter(ImageFilter.GaussianBlur(radius=blur_radius)), dtype=np.float32)
    residual = np.abs(equalized - blurred)

    gx = ndimage.sobel(equalized, axis=1)
    gy = ndimage.sobel(equalized, axis=0)
    grad = np.hypot(gx, gy)

    edge_band = build_edge_band(belt_mask, edge_width=edge_width)
    inner_band = belt_mask & ~edge_band

    scratch_threshold = np.percentile(residual[inner_band], config["scratch_percentile"]) if inner_band.any() else 255
    scratch_map = (residual > scratch_threshold) & inner_band
    scratch_map = ndimage.binary_opening(scratch_map, structure=np.ones((3, 3), dtype=bool))
    scratch_map = ndimage.binary_closing(scratch_map, structure=np.ones((9, 9), dtype=bool))

    edge_threshold = np.percentile(grad[edge_band], config["edge_percentile"]) if edge_band.any() else 255
    edge_map = (grad > edge_threshold) & edge_band
    edge_map = ndimage.binary_closing(edge_map, structure=np.ones((5, 5), dtype=bool))
    edge_map = ndimage.binary_dilation(edge_map, structure=np.ones((3, 3), dtype=bool))

    scratch_detections = component_boxes(
        scratch_map,
        min_pixels=max(config["scratch_min_pixels_floor"], int(width * height * config["scratch_min_pixels_ratio"])),
        width=width,
        height=height,
        label="scratch",
        score_scale=config["scratch_score_scale"],
        max_aspect_ratio=config["scratch_max_aspect_ratio"],
    )
    edge_detections = component_boxes(
        edge_map,
        min_pixels=max(config["edge_min_pixels_floor"], int(width * height * config["edge_min_pixels_ratio"])),
        width=width,
        height=height,
        label="edge_damage",
        score_scale=config["edge_score_scale"],
    )

    all_detections = merge_boxes(
        scratch_detections + edge_detections,
        iou_threshold=config["merge_iou_threshold"],
    )
    return all_detections


def resize_image_and_mask(
    image: np.ndarray,
    mask: np.ndarray,
    max_side: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    if max_side <= 0:
        return image, mask, 1.0

    height, width = image.shape[:2]
    current_max_side = max(height, width)
    if current_max_side <= max_side:
        return image, mask, 1.0

    scale = max_side / current_max_side
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))

    image_pil = Image.fromarray(image)
    resized_image = np.array(image_pil.resize((new_width, new_height), Image.Resampling.BILINEAR))

    mask_pil = Image.fromarray((mask.astype(np.uint8) * 255), mode="L")
    resized_mask = np.array(mask_pil.resize((new_width, new_height), Image.Resampling.NEAREST)) > 0
    return resized_image, resized_mask, scale


def scale_detections(
    detections: list[Detection],
    inverse_scale: float,
    width: int,
    height: int,
) -> list[Detection]:
    if inverse_scale == 1.0:
        return detections

    scaled: list[Detection] = []
    for det in detections:
        x0, y0, x1, y1 = det.bbox
        bbox = (
            max(0, min(width - 1, int(round(x0 * inverse_scale)))),
            max(0, min(height - 1, int(round(y0 * inverse_scale)))),
            max(0, min(width - 1, int(round(x1 * inverse_scale)))),
            max(0, min(height - 1, int(round(y1 * inverse_scale)))),
        )
        scaled.append(Detection(bbox=bbox, score=det.score, label=det.label))
    return scaled


def annotate_image(image: Image.Image, detections: Iterable[Detection]) -> Image.Image:
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)

    for det in detections:
        color = (255, 80, 80) if det.label == "scratch" else (255, 215, 0)
        draw.rectangle(det.bbox, outline=color, width=6)
        text_anchor = (det.bbox[0] + 4, max(0, det.bbox[1] - 26))
        draw.text(text_anchor, det.label, fill=color)

    return annotated


def write_json(output_path: Path, detections: list[Detection]) -> None:
    payload = {
        str(index): {"bbox_coordinates": [int(x0), int(y0), int(x1), int(y1)]}
        for index, (x0, y0, x1, y1) in enumerate((det.bbox for det in detections), start=1)
    }
    output_path.write_text(json.dumps(payload, indent=2))


def load_image(path: Path) -> Image.Image:
    with Image.open(path) as img:
        return img.convert("RGB")


def process_image(
    image_path: Path,
    label_dir: Path | None,
    output_dir: Path,
    config: dict,
    max_side: int,
    min_score: float,
    max_detections: int,
) -> list[Detection]:
    image = load_image(image_path)
    image_array = np.array(image)
    height, width = image_array.shape[:2]

    label_path = (label_dir / f"{image_path.stem}.txt") if label_dir else None
    belt_mask = parse_yolo_polygon(label_path, width, height) if label_path else None
    if belt_mask is None:
        belt_mask = fallback_roi_mask(image_array)

    resized_image, resized_mask, scale = resize_image_and_mask(image_array, belt_mask, max_side=max_side)
    detections = detect_damage(resized_image, resized_mask, config=config)
    detections = scale_detections(
        detections,
        inverse_scale=(1.0 / scale),
        width=width,
        height=height,
    )
    detections = filter_detections(detections, min_score=min_score, max_count=max_detections)

    annotated = annotate_image(image, detections)
    annotated.save(output_dir / image_path.name, quality=95)
    write_json(output_dir / f"{image_path.stem}.json", detections)
    return detections


def main() -> None:
    args = parse_args()
    image_dir = Path(args.image_dir)
    output_dir = Path(args.output_dir)
    config_path = Path(args.config)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not image_dir.exists():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")

    config = load_config(config_path)
    max_side = config["max_side"] if args.max_side is None else args.max_side
    min_score = config["min_score"] if args.min_score is None else args.min_score
    max_detections = config["max_detections"] if args.max_detections is None else args.max_detections

    label_dir = guess_label_dir(image_dir)
    images = iter_images(image_dir)
    if not images:
        raise RuntimeError(f"No images found in {image_dir}")

    if args.sample_limit > 0:
        images = images[: args.sample_limit]

    summary: dict[str, int] = {}
    for image_path in images:
        detections = process_image(
            image_path,
            label_dir,
            output_dir,
            config=config,
            max_side=max_side,
            min_score=min_score,
            max_detections=max_detections,
        )
        summary[image_path.name] = len(detections)

    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
