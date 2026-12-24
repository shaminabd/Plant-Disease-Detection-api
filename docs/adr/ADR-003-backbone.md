# ADR-003: MobileNetV3-Large as the provisional classifier
Status: provisional; to be repeated after fine-tuning (DR-07)
Context: choose by accuracy, macro-F1 and CPU speed; the field set must not be used for the choice (DR-03).
Decision: MobileNetV3-Large, best validation accuracy (94.7%; EfficientNet-B0 93.2%, ResNet50 92.3%).
Alternatives: ResNet50 (baseline, largest); EfficientNet-B0 (higher field score, 20.8% against 17.4%, but that set may not drive the choice).
Consequences: small and fast model; none of the three is usable on field photos yet.
