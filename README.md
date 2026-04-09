# Ripik AI Take-Home Submission

This repository contains a submission-ready heuristic pipeline for the conveyor belt damage assignment.

## Deliverables Included

- `pipeline.py`: runnable CLI inference pipeline
- `train.py`: reproducible config-generation script
- `model_weights/heuristic_config.json`: pipeline artifact used during inference
- `outputs/`: final annotated images and JSON predictions after running inference
- `README.md`: setup and reproduction guide

## What the pipeline does

- Reads images from `--image_dir`
- Loads a reproducible config from `model_weights/heuristic_config.json`
- Locates YOLO polygon labels in a sibling `labels/` directory
- Builds a belt ROI mask from those polygon labels
- Falls back to a simple dark-region ROI estimate if no label exists
- Generates defect proposals for:
  - `scratch`
  - `edge_damage`
- Writes:
  - annotated image
  - one JSON file per image with pixel bounding boxes

## Current assumption

The provided `.txt` files describe the conveyor belt outline, not defect boxes. This baseline uses those ROI labels to focus the detector on the belt region and then applies image-processing heuristics to find likely damage regions.

## Folder structure expected

The current dataset in this workspace is arranged like this:

```text
train/
  train/
    train/
      images/
      labels/
```

The pipeline expects the label folder to be a sibling of the image folder when labels are available.

## Setup

Install the required packages in your environment:

```bash
pip install numpy scipy pillow opencv-python
```

OpenCV is available in the current environment, but the baseline implementation remains compatible with `Pillow + numpy + scipy`.

## Training / Artifact Generation

This submission uses a heuristic detector, so `train.py` generates the reproducible configuration artifact rather than fitting a learned model.

```bash
python train.py --output_config model_weights/heuristic_config.json
```

## Run inference

```bash
python pipeline.py --image_dir train/train/train/images --output_dir outputs
```

Useful options:

```bash
python pipeline.py --image_dir train/train/train/images --output_dir outputs --config model_weights/heuristic_config.json --max_side 1600 --min_score 0.15 --max_detections 12
```

- `--config`: config artifact created by `train.py`
- `--max_side`: speeds up inference by resizing the longest side before detection
- `--min_score`: removes weaker detections
- `--max_detections`: caps the number of boxes per image
- `--sample_limit`: only processes the first N images for quick iteration

## Output format

For each input image:

- `<image_name>.jpg`: annotated image with bounding boxes
- `<image_name>.json`: detection JSON in the assignment format
- `summary.json`: quick count of detections per processed image

Example:

```json
{
  "1": {
    "bbox_coordinates": [100, 120, 260, 390]
  }
}
```

## Sample Tuning Run

```bash
python tune_sample.py --image_dir train/train/train/images --output_dir outputs_sample --sample_size 10 --config model_weights/heuristic_config.json
```

## Notes

- This submission uses a heuristic approach because the provided labels describe the belt ROI rather than defect bounding boxes.
- The config artifact in `model_weights/` is the equivalent of the model deliverable for this approach.
- Temporary development folders such as `outputs_one/` and `outputs_sample_fast/` are not part of the final deliverable set.
