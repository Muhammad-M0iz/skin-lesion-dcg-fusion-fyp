# Skin Disease Classification Using CNN–Vision Transformer Fusion (BSIT-S26-001)

**Authors:** Afifa Riaz (`03-135231-044`), Muhammad Moiz (`03-135231-047`), Muhammad Ahmed (`03-135231-053`)  
**Supervisor:** Dr. Shahid Mehmood — Department of Computer Sciences, Bahria University, Lahore Campus  
**Live Web Demo:** https://gated-fusion.app/ (Frontend: React/Vite on Vercel; Backend: `moiz300/gated-fusion` on Hugging Face Spaces ZeroGPU)  
**Final Model Weights (V45):** Kaggle Dataset `afifa44/dcn-highres` (version 2: `v45_heavy_dcg_best.pt`)

This repository consolidates every executed training notebook, controlled ablation, evaluation log, prediction CSV, and confusion matrix supporting the claims and tables in the FYP thesis.

---

## Claim-to-Evidence Verification Matrix

| Thesis Section / Table | Claim / Metric | Proof File(s) in This Repo |
|---|---|---|
| **Sec. 3.1.4–3.1.5** (Leakage & Split) | Random 80/20 split leaks **39.49%** of val images; strict `GroupShuffleSplit(seed=42)` gives **7,991 train / 1,025 val / 999 test images (747 test lesions)** | [`01_ham10000_lesion_split_executed.ipynb`](01_leakage_analysis_and_split/01_ham10000_lesion_split_executed.ipynb), [`split_summary.json`](01_leakage_analysis_and_split/split_summary.json), [`test_lesions.csv`](01_leakage_analysis_and_split/test_lesions.csv) |
| **Tables 4.1 & 4.3** (CNN Baselines) | **ResNet-50:** 75.98% img / 82.06% lesion<br>**DenseNet-121:** 81.88% img / 86.21% lesion<br>**EfficientNet-B4:** 81.88% img / 86.88% lesion<br>**ConvNeXt-Small (matched):** **89.19% img / 91.83% lesion** (F1 82.62%)<br>**ConvNeXt-Small (Kaggle solo / GeM / no-aug):** 91.43%–91.83% lesion (F1 81.46%–82.68%) | [`01_CNN_ResNet-50_and_DenseNet-121.ipynb`](02_single_backbone_baselines/01_CNN_ResNet-50_and_DenseNet-121.ipynb)<br>[`02_CNN_EfficientNet-B4_and_ViT_ViT-S16.ipynb`](02_single_backbone_baselines/02_CNN_EfficientNet-B4_and_ViT_ViT-S16.ipynb)<br>[`04_ConvNeXt-Small_Matched_Recipe.py`](02_single_backbone_baselines/04_ConvNeXt-Small_Matched_Recipe.py), [`convnext_matched_results.json`](02_single_backbone_baselines/convnext_matched_results.json)<br>[`06_ConvNeXt-Small_Solo_Kaggle.ipynb`](02_single_backbone_baselines/06_ConvNeXt-Small_Solo_Kaggle.ipynb) ([`.log`](02_single_backbone_baselines/06_ConvNeXt-Small_Solo_Kaggle.log))<br>[`07_ConvNeXt-Small_GeM_Kaggle.ipynb`](02_single_backbone_baselines/07_ConvNeXt-Small_GeM_Kaggle.ipynb) ([`.log`](02_single_backbone_baselines/07_ConvNeXt-Small_GeM_Kaggle.log)) |
| **Tables 4.2 & 4.4** (ViT Baselines) | **ViT-S/16:** 88.99% img / 91.43% lesion (F1 78.32%)<br>**ViT-S/16 (Kaggle solo / no-aug):** 90.63% / 90.23% lesion<br>**Swin-Tiny:** 89.29% img / 91.30% lesion (F1 78.93%) | [`02_CNN_EfficientNet-B4_and_ViT_ViT-S16.ipynb`](02_single_backbone_baselines/02_CNN_EfficientNet-B4_and_ViT_ViT-S16.ipynb)<br>[`03_CNN_ConvNeXt-Small_and_ViT_Swin-Tiny.ipynb`](02_single_backbone_baselines/03_CNN_ConvNeXt-Small_and_ViT_Swin-Tiny.ipynb)<br>[`05_ViT-S16_Solo_Kaggle.ipynb`](02_single_backbone_baselines/05_ViT-S16_Solo_Kaggle.ipynb) ([`.log`](02_single_backbone_baselines/05_ViT-S16_Solo_Kaggle.log))<br>[`08_NoAug_Single_Backbones_ViT-S16_ConvNeXt-S_Kaggle.ipynb`](02_single_backbone_baselines/08_NoAug_Single_Backbones_ViT-S16_ConvNeXt-S_Kaggle.ipynb) ([`.log`](02_single_backbone_baselines/08_NoAug_Single_Backbones_ViT-S16_ConvNeXt-S_Kaggle.log)) |
| **Table 5.1** (Simple Concatenation) | **Soft-target CE:** 89.59% img / 92.50% lesion (F1 83.18%)<br>**Focal (γ=2, controlled):** 88.89% img / 91.57% lesion (F1 81.38%) | [`01_Fusion_Simple_Concatenation_SoftCE.ipynb`](03_fusion_ablations/01_Fusion_Simple_Concatenation_SoftCE.ipynb)<br>[`02_Fusion_Simple_Concatenation_Focal_Controlled.py`](03_fusion_ablations/02_Fusion_Simple_Concatenation_Focal_Controlled.py), [`concat_focal_results.json`](03_fusion_ablations/concat_focal_results.json) |
| **Table 5.2** (Learnable Alpha, 384×384) | **89.59% img** (P 86%, R 77%, F1 79.15%) / **92.10% lesion** (F1 82.60%), learned **α = 0.463** (EMA) | [`03_Fusion_Learnable_Alpha.ipynb`](03_fusion_ablations/03_Fusion_Learnable_Alpha.ipynb), [`03b_Learnable_Alpha_ImageLevel_Eval.ipynb`](03_fusion_ablations/03b_Learnable_Alpha_ImageLevel_Eval.ipynb)<br>[`03c_Learnable_Alpha_Kaggle_Eval.ipynb`](03_fusion_ablations/03c_Learnable_Alpha_Kaggle_Eval.ipynb) ([`.log`](03_fusion_ablations/03c_Learnable_Alpha_Kaggle_Eval.log)) |
| **Table 5.3** (Baseline DCG, 384×384) | **90.59% img** (P 87%, R 78%, F1 79.85%) / **92.90% lesion** (F1 83.04%), mean gate Z ≈ 0.42 | [`04_Fusion_Baseline_Dynamic_Channel_Gating.ipynb`](03_fusion_ablations/04_Fusion_Baseline_Dynamic_Channel_Gating.ipynb), [`04b_Baseline_DCG_ImageLevel_Eval.ipynb`](03_fusion_ablations/04b_Baseline_DCG_ImageLevel_Eval.ipynb)<br>[`04c_Baseline_DCG_Kaggle_Eval.ipynb`](03_fusion_ablations/04c_Baseline_DCG_Kaggle_Eval.ipynb) ([`.log`](03_fusion_ablations/04c_Baseline_DCG_Kaggle_Eval.log)) |
| **Tables 5.4–5.6** (Enhanced DCG, 448×448) | **91.49% img** (P 88%, R 78%, F1 80.31%) / **93.44% lesion** (P 91%, R 81%, F1 84.47%, Mel F1 0.74); **Non-static gate Z:** mean 0.449, channel SD 0.176, class range 0.427–0.455 | [`05_Fusion_Enhanced_DCG_Focal_Loss_FINAL.ipynb`](03_fusion_ablations/05_Fusion_Enhanced_DCG_Focal_Loss_FINAL.ipynb), [`05b_Enhanced_DCG_Full_Eval_and_Gate_Stats.py`](03_fusion_ablations/05b_Enhanced_DCG_Full_Eval_and_Gate_Stats.py), [`enhanced_dcg_full_eval_and_gate_stats.json`](03_fusion_ablations/enhanced_dcg_full_eval_and_gate_stats.json)<br>[`05c_Enhanced_DCG_V45_Kaggle_Run.ipynb`](03_fusion_ablations/05c_Enhanced_DCG_V45_Kaggle_Run.ipynb) |
| **Table 5.7** (External Validation) | **ISIC 2018 Task 3 (1,512 images, zero retraining):** **86.97% acc**, **82.13% macro-F1**, **79.18% balanced acc** | [`eval_isic2018_external.py`](04_external_validation_isic2018/eval_isic2018_external.py), [`isic2018_results.json`](04_external_validation_isic2018/isic2018_results.json), [`cm_v45_isic2018_external.png`](04_external_validation_isic2018/cm_v45_isic2018_external.png) |
| **Sec. 4.6 & Table 4.7** (Offline Mobile Edge) | **ConvNeXt-Femto FP16 ONNX (9.3 MB):** **90.23% lesion acc / 80.60% macro-F1** on 747 test lesions | [`train_mobile_femto.py`](05_mobile_edge_convnext_femto/train_mobile_femto.py), [`lesion_metrics.txt`](05_mobile_edge_convnext_femto/lesion_metrics.txt), [`convnext_femto_fp16.onnx`](05_mobile_edge_convnext_femto/convnext_femto_fp16.onnx) |
| **Larger-Backbone Plateau Ablations** | **ConvNeXt-Base + DINOv2-Base (4-Tile TTA):** 94.38% lesion acc / **84.89% macro-F1** (only **+0.42% F1** over V45 Small at >3× compute)<br>**DINOv2 / ConvNeXt Solo & Concat:** 92.37% solo, 92.77% concat (still below V45 DCG) | [`01_ConvNeXt-Base_DINOv2-Base_4TileTTA_DCG_Kaggle.ipynb`](06_larger_backbone_ablations/01_ConvNeXt-Base_DINOv2-Base_4TileTTA_DCG_Kaggle.ipynb) ([`.log`](06_larger_backbone_ablations/01_ConvNeXt-Base_DINOv2-Base_4TileTTA_DCG_Kaggle.log))<br>[`02_DINOv2_ConvNeXt_Solo_and_Concat_Baselines_Kaggle.ipynb`](06_larger_backbone_ablations/02_DINOv2_ConvNeXt_Solo_and_Concat_Baselines_Kaggle.ipynb) ([`.log`](06_larger_backbone_ablations/02_DINOv2_ConvNeXt_Solo_and_Concat_Baselines_Kaggle.log)) |
| **Sec. 4.5** (Web Deployment) | Live demo at **https://gated-fusion.app/**: upload dermoscopic images or evaluate any of the 747 held-out test lesions with the frozen V45 DCG model. Uploads pass a CLIP input gate (**99.8%** HAM10000 test accepted, **98.5–100%** non-dermoscopic images rejected) | [`07_web_frontend/`](07_web_frontend), [`08_web_server_hf_space/app.py`](08_web_server_hf_space/app.py), [`clip_gate_results.json`](08_web_server_hf_space/clip_gate_results.json) |

---

## Repository Structure

```text
├── 01_leakage_analysis_and_split/    # HAM10000 GroupShuffleSplit (seed=42) & exact split CSVs
├── 02_single_backbone_baselines/     # ResNet-50, DenseNet-121, EfficientNet-B4, ConvNeXt-S (matched & Kaggle), ViT-S/16, Swin-T
├── 03_fusion_ablations/              # Concat (CE & Focal), Learnable Alpha, Baseline DCG, Enhanced DCG + gate stats & Kaggle logs
├── 04_external_validation_isic2018/  # Zero-retraining evaluation on 1,512 ISIC 2018 Task 3 test images
├── 05_mobile_edge_convnext_femto/    # Offline Android ConvNeXt-Femto model, ONNX FP16 export & metrics
├── 06_larger_backbone_ablations/     # ConvNeXt-Base + DINOv2-Base (4-Tile TTA) & DINOv2 solo/concat plateau evidence
├── 07_web_frontend/                  # React/Vite site deployed at https://gated-fusion.app/ (Vercel)
└── 08_web_server_hf_space/           # Gradio backend (app.py) on Hugging Face Spaces ZeroGPU + CLIP input gate
```

---

## Web Server API

The live demo backend runs on Hugging Face Spaces (ZeroGPU) and exposes a public Gradio API.

- **Space:** https://huggingface.co/spaces/moiz300/gated-fusion
- **API base URL:** https://moiz300-gated-fusion.hf.space
- **Interactive API docs:** https://moiz300-gated-fusion.hf.space/?view=api
- **Frontend:** https://gated-fusion.app/

| Endpoint | Purpose |
|---|---|
| [`/get_grouped_lesions`](https://moiz300-gated-fusion.hf.space/?view=api) | List the 747 held-out test lesions grouped by class |
| [`/evaluate_test_lesion`](https://moiz300-gated-fusion.hf.space/?view=api) | Run the frozen V45 DCG model on a test lesion and compare with its ground truth |
| [`/get_lesion_thumbnails`](https://moiz300-gated-fusion.hf.space/?view=api) | Preview images for the lesion browser |
| [`/predict_uploaded_images`](https://moiz300-gated-fusion.hf.space/?view=api) | Classify uploaded dermoscopic images (CLIP input gate → DCG, 8-view averaging) |

```python
from gradio_client import Client, handle_file
client = Client("moiz300/gated-fusion")
print(client.predict("HAM_0000239", api_name="/evaluate_test_lesion"))
print(client.predict([handle_file("lesion.jpg")], api_name="/predict_uploaded_images"))
```

Full endpoint reference and input-gate results: [`08_web_server_hf_space/README.md`](08_web_server_hf_space/README.md).
