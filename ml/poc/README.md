# Proof of concept: does the classifier work on field photos? (risk R1)

Frozen ImageNet backbones (ResNet50, EfficientNet-B0, MobileNetV3-Large) with a linear
classifier, trained on a PlantVillage subset (up to 150 photos per class, 38 classes) and
tested on held-out PlantVillage leaves and on PlantDoc field photos.

## Run (from the repository root, Python 3.11+, CPU is enough)

    pip install -r ml/requirements.txt
    python -m ml.poc.download --data data        # weights and datasets, about 20 min
    python -m ml.poc.experiment --data data      # about 15 min on 2 CPU cores
    python -m ml.poc.export --data data          # ONNX model and parity check
    python -m pytest -v tests
    python -m ml.poc.predict path/to/leaf.jpg --model-file data/mobilenetv3_large.onnx

## Results (results/*.json, seed 42)

| Model | Validation acc. | Lab test acc. | Field acc. (95% CI) | Field macro-F1 |
|---|---|---|---|---|
| ResNet50 (baseline) | 92.3% | 93.4% | 17.7% (16.2-19.2) | 0.163 |
| EfficientNet-B0 | 93.2% | 95.5% | 20.8% (19.2-22.3) | 0.174 |
| MobileNetV3-Large | 94.7% | 95.2% | 17.4% (16.0-18.9) | 0.155 |

## Limits

- Only the linear classifier is trained; no fine-tuning, no augmentation, one seed.
- 1671 of 5700 PlantVillage photos have no record in leaf-map.json and are treated as
  separate leaves, so the lab score may be slightly optimistic.
- Field test covers 28 of 38 classes. PlantDoc labels are not re-checked.
- No Grad-CAM, not-a-leaf rule, blur check, API or web interface yet.
- The threshold 0.60 is a placeholder; it is not yet chosen on rejection sets.

Datasets: PlantVillage (github.com/spMohanty/PlantVillage-Dataset), PlantDoc
(github.com/pratikkayal/PlantDoc-Dataset, CC BY 4.0). Images are not stored in Git.
