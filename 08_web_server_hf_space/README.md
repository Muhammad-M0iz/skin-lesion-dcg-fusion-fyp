# Web Server — Hugging Face Space (`moiz300/gated-fusion`)

Gradio backend serving the frozen Enhanced DCG model (`v45_heavy_dcg_best.pt`) on Hugging Face ZeroGPU.

- **Space:** https://huggingface.co/spaces/moiz300/gated-fusion
- **Base URL:** https://moiz300-gated-fusion.hf.space
- **API docs (auto-generated):** https://moiz300-gated-fusion.hf.space/?view=api

The model weights and the 999-image HAM10000 test split are downloaded at start-up from the Hugging Face dataset `moiz300/ham10000-test-split`.

## Files

| File | Purpose |
|---|---|
| `app.py` | Gradio app + API endpoints |
| `requirements.txt` | Python dependencies (do **not** add `transformers`: it breaks ZeroGPU CUDA init on this Space) |
| `clip_gate.npz` | Upload input gate: logistic-regression weights on frozen OpenAI CLIP ViT-B/32 image features |
| `clip_gate_results.json` | Gate training/evaluation results |
| `SPACE_README.md` | The Space's own config header (SDK, hardware) |

## Endpoints

| Endpoint | Input | Output |
|---|---|---|
| `/get_grouped_lesions` | — | `{class name: [lesion IDs]}` for the 747 held-out test lesions |
| `/evaluate_test_lesion` | `selected_lesion_id` (e.g. `HAM_0000239`) | Per-image predictions, averaged 7-class probabilities, true label, correctness, latency |
| `/get_lesion_thumbnails` | comma-separated lesion IDs (max 48), thumbnail size | `{id: {dx, label, images: [{image_id, thumb}]}}` (base64 JPEG previews) |
| `/predict_uploaded_images` | list of image files (max 8) | `{rejected, message, predicted_pathology, probabilities, images: [{filename, skin_score, accepted, predicted_pathology, confidence}], latency_ms, gpu_ms}` |

```javascript
import { Client, handle_file } from "@gradio/client";
const client = await Client.connect("moiz300/gated-fusion");
const res = await client.predict("/predict_uploaded_images", [[handle_file(file)]]);
```

```python
from gradio_client import Client, handle_file
c = Client("moiz300/gated-fusion")
print(c.predict([handle_file("lesion.jpg")], api_name="/predict_uploaded_images"))
```

## Upload pipeline (`/predict_uploaded_images`)

1. **Border trimming:** removes plain page/UI margins from screenshots.
2. **Input gate:** CLIP ViT-B/32 (frozen) → 512-D feature → logistic regression. Images scoring below 0.5 are rejected and never reach the diagnostic model.
3. **Diagnosis:** frozen DCG model, 448×448, averaged over 8 flip/rotation views per image, then averaged across uploaded images.
4. Uploads are processed in memory and not stored.

The test-set endpoint (`/evaluate_test_lesion`) is unchanged and reproduces the thesis evaluation pipeline.

## Input-gate results

Trained on 4,600 HAM10000 **training** images (test excluded) vs. ~6,800 negatives; evaluated on held-out images.

| Set | Result |
|---|---|
| HAM10000 test (999 images) | 99.8% accepted |
| HAM10000 test shown as screenshots | 99.8% accepted |
| PH2 (external dermoscopy, 200) | 100% accepted |
| ISIC 2019, non-HAM (BCN20000 + MSK, 1,735) | 95.4% accepted |
| ISIC 2020 (823) | 95.5% accepted |
| DermNet clinical photos | 99.5% rejected |
| Acne (DermNet) | 99.75% rejected |
| Phone photos of lesions (PAD-UFES-20) | 98.5% rejected |
| Faces (LFW) / everyday photos (Imagenette) / screenshots & documents | 100% rejected |

The classifier is closed-set: dermoscopy of lesion types outside the 7 classes (e.g. SCC) passes the gate and is mapped to the closest known class.
