import argparse
from pathlib import Path

from pipeline import guess_label_dir, iter_images, load_config, process_image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the conveyor-belt pipeline on a small sample.")
    parser.add_argument("--image_dir", required=True, help="Folder containing input images.")
    parser.add_argument("--output_dir", required=True, help="Folder where sampled outputs will be saved.")
    parser.add_argument(
        "--config",
        default="model_weights/heuristic_config.json",
        help="Path to the pipeline config JSON.",
    )
    parser.add_argument("--sample_size", type=int, default=10, help="Number of images to process.")
    parser.add_argument("--max_side", type=int, default=None, help="Resize longest side before detection.")
    parser.add_argument("--min_score", type=float, default=None, help="Minimum detection score to keep.")
    parser.add_argument("--max_detections", type=int, default=None, help="Maximum detections per image.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image_dir = Path(args.image_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config = load_config(Path(args.config))
    max_side = config["max_side"] if args.max_side is None else args.max_side
    min_score = config["min_score"] if args.min_score is None else args.min_score
    max_detections = config["max_detections"] if args.max_detections is None else args.max_detections

    images = iter_images(image_dir)[: args.sample_size]
    label_dir = guess_label_dir(image_dir)

    print(f"Processing {len(images)} images from {image_dir}")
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
        print(f"{image_path.name}: {len(detections)} detections")


if __name__ == "__main__":
    main()
