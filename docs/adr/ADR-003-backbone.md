# ADR-003: EfficientNet-B0 as the classifier, trained on laboratory and field photos
Status: accepted for the midterm; second version of 26.12.2026
Context: the first version learned only from PlantVillage laboratory leaves. It was right on 28.7% of field photos and did not know fruits. The model is chosen by validation score and CPU speed; PlantDoc must not be used for the choice (DR-03, DR-07).
Decision: add field photos of leaves, fruits and ears from PlantWild and PlantSeg, extend the list from 38 to 84 classes, and keep EfficientNet-B0.

| Model | Validation score | Lab test | Field test, 80 classes | PlantDoc, 28 classes (95% CI) | ONNX on CPU, median |
|---|---|---|---|---|---|
| **EfficientNet-B0** | 0.831 | 97.8% | 72.2% | **59.1%** (57.2-61.0) | 10.5 ms |
| ResNet50 | 0.832 | 97.2% | 71.1% | 59.6% (57.8-61.5) | 24.6 ms |
| MobileNetV3-Large | 0.815 | 97.4% | 70.9% | 57.4% (55.4-59.2) | 6.6 ms |

Validation score = mean macro-F1 on laboratory and field validation photos. EfficientNet-B0 and ResNet50 are equal within the noise of one seed (0.8309 and 0.8315), so the faster one was taken.

| The same photos, EfficientNet-B0 | First version | Second version |
|---|---|---|
| PlantDoc, 2,566 photos | 28.7% | 59.1% |
| Field test, 931 photos of classes that both versions know | 18.6% | 70.5% |

The second version chooses among 84 classes, the first among 38.

Data: 10,348 laboratory and 12,647 field photos for training; 2,072 field photos each for validation and test. A new class needs at least 60 different photos. Photos that are nearly the same (cosine similarity of ImageNet features above 0.85, checked by eye) stay in one part, and 781 photos that look like a PlantDoc photo were removed. Files: `ml/training/results/`; first version: `ml/training/results/v1_lab_photos/`.
Alternatives: ResNet50 (2.3 times slower, no better); MobileNetV3-Large (faster, slightly weaker); photos from plant care sites (about one photo per disease, too few).
Consequences:
- Several things changed at once (field photos, whole photo instead of the centre, 288 instead of 224 pixels, mixed photos, more epochs). Their separate effects were not measured.
- About 4 of 10 PlantDoc photos are still wrong. Weak classes: tomato bacterial spot (27% found), cherry powdery mildew (36%), virus mosaics (40-47%).
- All three field sets were collected from the internet. A few copies may remain, and our own photos (DR-04) are still needed as an independent test.
- One seed. The field sets allow non-commercial use only.
