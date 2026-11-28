# /predict_uploaded_images (Space contract expected by the frontend)

Input: one argument, a list of image files (`gr.File(file_count="multiple")`).

Output: one JSON element (`gr.JSON`):

```json
{
  "rejected": false,
  "message": "optional text shown when rejected",
  "predicted_pathology": "Melanoma (MEL)",
  "probabilities": {"MEL": 0.91, "NV": 0.05, "BKL": 0.02, "BCC": 0.01, "AKIEC": 0.005, "DF": 0.003, "VASC": 0.002},
  "images": [
    {"filename": "a.jpg", "skin_score": 0.999, "accepted": true,
     "predicted_pathology": "Melanoma (MEL)", "confidence": 0.9}
  ],
  "latency_ms": 2200.0,
  "gpu_ms": 2100.0
}
```

- CLIP gate (threshold 0.75) runs per image first; gated-out images get `accepted: false` and are excluded from averaging.
- If every image is gated out, return `rejected: true` and skip the DCG model.
- `probabilities` may also be a list of `{label, confidence}`.
- Process in memory; do not store uploads.
