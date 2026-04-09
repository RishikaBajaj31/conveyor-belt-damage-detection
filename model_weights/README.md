This submission uses a heuristic, configuration-driven detector rather than a learned neural network.

`heuristic_config.json` is the reproducible artifact consumed by `pipeline.py`.

It stores the tuned parameters for:

- resize during inference
- score filtering
- scratch proposal generation
- edge-damage proposal generation
- bounding-box merging

To regenerate the artifact:

```bash
python train.py --output_config model_weights/heuristic_config.json
```
