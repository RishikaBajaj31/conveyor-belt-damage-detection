import argparse
import json
from pathlib import Path


DEFAULT_CONFIG = {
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
        description="Create a reproducible configuration artifact for the heuristic conveyor-belt pipeline."
    )
    parser.add_argument(
        "--output_config",
        default="model_weights/heuristic_config.json",
        help="Where to save the generated pipeline configuration.",
    )
    parser.add_argument("--max_side", type=int, default=DEFAULT_CONFIG["max_side"])
    parser.add_argument("--min_score", type=float, default=DEFAULT_CONFIG["min_score"])
    parser.add_argument("--max_detections", type=int, default=DEFAULT_CONFIG["max_detections"])
    parser.add_argument("--scratch_percentile", type=float, default=DEFAULT_CONFIG["scratch_percentile"])
    parser.add_argument("--edge_percentile", type=float, default=DEFAULT_CONFIG["edge_percentile"])
    parser.add_argument(
        "--scratch_min_pixels_ratio",
        type=float,
        default=DEFAULT_CONFIG["scratch_min_pixels_ratio"],
    )
    parser.add_argument(
        "--edge_min_pixels_ratio",
        type=float,
        default=DEFAULT_CONFIG["edge_min_pixels_ratio"],
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = dict(DEFAULT_CONFIG)
    config.update(
        {
            "max_side": args.max_side,
            "min_score": args.min_score,
            "max_detections": args.max_detections,
            "scratch_percentile": args.scratch_percentile,
            "edge_percentile": args.edge_percentile,
            "scratch_min_pixels_ratio": args.scratch_min_pixels_ratio,
            "edge_min_pixels_ratio": args.edge_min_pixels_ratio,
        }
    )

    output_path = Path(args.output_config)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(config, indent=2))
    print(f"Saved heuristic config to {output_path}")


if __name__ == "__main__":
    main()
