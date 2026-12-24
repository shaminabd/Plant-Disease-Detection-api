# ADR-002: ONNX Runtime for prediction, PyTorch only for the heatmap
Status: accepted for prediction; heatmap part to be checked when Grad-CAM is built
Context: CPU only, diagnosis within 10 s (NFR-01), heatmap required (FR-11).
Decision: serve predictions with ONNX Runtime; compute Grad-CAM with PyTorch from the same weights.
Alternatives: PyTorch for both: one runtime and no export step, but slower prediction.
Evidence: PoC, 200 photos: same top-1 in 200/200; median model time 5.5 ms (ONNX) against 12.7 ms (PyTorch), MobileNetV3, 2 vCPU.
Consequences: an export and parity step on each model change; two runtimes until the heatmap is measured.
