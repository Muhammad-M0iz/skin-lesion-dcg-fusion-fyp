import os
import glob
import time
import io
import base64
import torch
import zipfile
import timm
import spaces
import numpy as np
import pandas as pd
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image, ImageChops
from functools import lru_cache
import json
import gradio as gr
from huggingface_hub import hf_hub_download

# ══════════════════════════════ 1. RESOURCE INGESTION ══════════════════════════════
DATASET_REPO = "moiz300/ham10000-test-split"
ZIP_FILENAME = "ham10000_test_split.zip"
WEIGHTS_FILENAME = "v45_heavy_dcg_best.pt"
EXTRACT_DIR = "test_split"

if not os.path.exists(EXTRACT_DIR):
    print("Streaming test split package from HF Datasets container...")
    try:
        zip_path = hf_hub_download(repo_id=DATASET_REPO, filename=ZIP_FILENAME, repo_type="dataset")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(EXTRACT_DIR)
        print("Dataset extraction complete.")
    except Exception as e:
        print(f"Dataset download error: {e}")

DX_MAPPING = {
    'akiec': 'Actinic Keratosis (AKIEC)',
    'bcc': 'Basal Cell Carcinoma (BCC)',
    'bkl': 'Benign Keratosis (BKL)',
    'df': 'Dermatofibroma (DF)',
    'mel': 'Melanoma (MEL)',
    'nv': 'Melanocytic Nevus (NV)',
    'vasc': 'Vascular Lesion (VASC)'
}

METADATA_CSV = os.path.join(EXTRACT_DIR, "test_metadata.csv")
lesion_groups = {}
dropdown_choices = []
catalog_by_class = {}

if os.path.exists(METADATA_CSV):
    test_df = pd.read_csv(METADATA_CSV)
    
    for lid, group in test_df.groupby('lesion_id'):
        raw_dx = str(group['dx'].iloc[0]).lower()
        readable_class = DX_MAPPING.get(raw_dx, raw_dx.upper())
        
        lesion_groups[str(lid)] = {
            'paths': [os.path.join(EXTRACT_DIR, p) for p in group['relative_path'].tolist()],
            'image_ids': group['image_id'].tolist(),
            'dx': raw_dx
        }
        
        if readable_class not in catalog_by_class:
            catalog_by_class[readable_class] = []
        if str(lid) not in catalog_by_class[readable_class]:
            catalog_by_class[readable_class].append(str(lid))

    sorted_df = test_df.sort_values(by=['dx', 'lesion_id'])
    unique_lesions_sorted = sorted_df.drop_duplicates(subset=['lesion_id'])
    
    for _, row in unique_lesions_sorted.iterrows():
        lid = str(row['lesion_id'])
        raw_dx = str(row['dx']).lower()
        readable_class = DX_MAPPING.get(raw_dx, raw_dx.upper())
        dropdown_choices.append((f"{readable_class.upper()} ──► {lid}", lid))

def get_grouped_lesions():
    """API Endpoint: Returns categorized catalog for dynamic React dropdowns"""
    return catalog_by_class

def pil_to_base64(pil_img):
    """Helper: Converts PIL image to inline Base64 data URI for React rendering"""
    buffered = io.BytesIO()
    pil_img.save(buffered, format="JPEG", quality=85)
    img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{img_str}"

# ══════════════════════════════ 2. MODEL ARCHITECTURE ══════════════════════════════
IMG_SIZE = 448
CLASS_NAMES = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
NC = len(CLASS_NAMES)
Mn, Sd = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

val_tf = transforms.Compose([
    transforms.Resize(IMG_SIZE + 32), 
    transforms.CenterCrop(IMG_SIZE), 
    transforms.ToTensor(), 
    transforms.Normalize(Mn, Sd)
])

class DynamicChannelGating(nn.Module):
    def __init__(self, num_classes=NC, embed_dim=512):
        super().__init__()
        self.vit = timm.create_model("vit_small_patch16_224", pretrained=False, img_size=IMG_SIZE, num_classes=0)
        self.cnn = timm.create_model("convnext_small", pretrained=False, num_classes=0)
        
        self.vit_proj = nn.Sequential(nn.Linear(384, embed_dim), nn.LayerNorm(embed_dim))
        self.cnn_proj = nn.Sequential(nn.Linear(768, embed_dim), nn.LayerNorm(embed_dim))
        
        self.gate_generator = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim // 4),
            nn.GELU(),
            nn.Linear(embed_dim // 4, embed_dim),
            nn.Sigmoid()
        )
        
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(embed_dim, num_classes)
        )

    def forward(self, x):
        v_raw = self.vit(x) 
        c_raw = self.cnn(x) 
        v_alg = self.vit_proj(v_raw)
        c_alg = self.cnn_proj(c_raw)
        concat_features = torch.cat([v_alg, c_alg], dim=1) 
        Z = self.gate_generator(concat_features) 
        fused = (Z * v_alg) + ((1.0 - Z) * c_alg)
        logits = self.classifier(fused)
        return logits, Z.mean().item()

model = DynamicChannelGating(num_classes=NC)
LOCAL_WEIGHTS_PATH = "v45_heavy_dcg_best.pt"

if not os.path.exists(LOCAL_WEIGHTS_PATH):
    try:
        LOCAL_WEIGHTS_PATH = hf_hub_download(repo_id=DATASET_REPO, filename=WEIGHTS_FILENAME, repo_type="dataset")
    except Exception as e:
        print(f"Error streaming weights: {e}")

if os.path.exists(LOCAL_WEIGHTS_PATH):
    checkpoint = torch.load(LOCAL_WEIGHTS_PATH, map_location="cpu")
    model.load_state_dict(checkpoint["model_state"])
model.eval()

# ══════════════════════════════ 3. ACCELERATED INFERENCE ══════════════════════════════
@spaces.GPU
def gpu_inference(batch_tensor):
    global model
    model = model.to("cuda")
    batch_tensor = batch_tensor.to("cuda")
    with torch.amp.autocast("cuda"):
        with torch.no_grad():
            logits, _ = model(batch_tensor)
            probs = F.softmax(logits, dim=1)
    return probs.cpu().numpy()

def evaluate_test_lesion(selected_lesion_id, progress=gr.Progress(track_tqdm=False)):
    if not selected_lesion_id or selected_lesion_id not in lesion_groups:
        return None, "Invalid Selection", "", {}, "No matching records.", "0.0 ms", {}

    start_time = time.perf_counter()

    progress(0.2, desc="Loading & encoding lesion perspectives...")
    data = lesion_groups[selected_lesion_id]
    image_paths = data['paths']
    image_ids = data['image_ids']
    true_dx = data['dx'].lower()

    pil_images = [Image.open(p).convert("RGB") for p in image_paths]
    tensors = [val_tf(img) for img in pil_images]
    batch_tensor = torch.stack(tensors)

    progress(0.5, desc="Executing ZeroGPU Dynamic Channel Gating pass...")
    gpu_start = time.perf_counter()
    probs_matrix = gpu_inference(batch_tensor)
    gpu_time_ms = (time.perf_counter() - gpu_start) * 1000

    progress(0.8, desc="Aggregating multi-view evidence...")
    per_image_preds = probs_matrix.argmax(axis=1)
    avg_probs = np.mean(probs_matrix, axis=0)
    pred_idx = np.argmax(avg_probs)
    pred_dx = CLASS_NAMES[pred_idx]
    confidence = float(avg_probs[pred_idx])

    total_time_ms = (time.perf_counter() - start_time) * 1000

    is_correct = (pred_dx == true_dx)
    status = "✅ CORRECT LESION-LEVEL PREDICTION" if is_correct else "❌ MISCLASSIFIED PATIENT LESION"
    readable_truth = DX_MAPPING.get(true_dx, true_dx.upper())

    # Build Base64 instances array specifically for React UI
    instance_payload = []
    gallery_items = []
    for i, img in enumerate(pil_images):
        base64_str = pil_to_base64(img)
        inst_pred = CLASS_NAMES[per_image_preds[i]].upper()
        inst_conf = float(probs_matrix[i][per_image_preds[i]])
        
        instance_payload.append({
            "image_id": image_ids[i],
            "view_number": i + 1,
            "base64": base64_str,
            "prediction": inst_pred,
            "confidence": inst_conf
        })
        
        gallery_items.append((img, f"Perspective View {i+1}\nPred: {inst_pred} ({inst_conf*100:.1f}%)"))

    prob_dict = {CLASS_NAMES[i].upper(): float(avg_probs[i]) for i in range(NC)}
    latency_str = f"{total_time_ms:.1f} ms (GPU Pass: {gpu_time_ms:.1f} ms)"

    summary = (
        f"Selected Lesion Target ID: {selected_lesion_id}\n"
        f"Total Mapped Images Evaluated: {len(image_paths)}\n"
        f"Biological Ground Truth: {readable_truth.upper()}\n"
        f"Averaged Aggregation Prediction: {pred_dx.upper()} ({confidence*100:.2f}%)\n"
        f"Diagnostic Verification Status: {status}\n"
        f"Inference Benchmark Latency: {latency_str}"
    )

    # React JSON payload
    react_payload = {
        "lesion_id": selected_lesion_id,
        "is_correct": is_correct,
        "true_pathology": readable_truth,
        "predicted_pathology": DX_MAPPING.get(pred_dx, pred_dx.upper()),
        "confidence": confidence,
        "total_instances": len(image_paths),
        "instances": instance_payload,
        "probabilities": prob_dict,
        "telemetry": {
            "total_ms": round(total_time_ms, 2),
            "gpu_ms": round(gpu_time_ms, 2)
        }
    }

    progress(1.0, desc="Evaluation complete!")
    return gallery_items, status, readable_truth.upper(), prob_dict, summary, latency_str, react_payload


# ══════════════════════════════ 3b. CLIP DOMAIN GATE (uploads only) ══════════════════════════════
import open_clip

import utils.transport
import utils.session
# Input gate: logistic-regression probe on frozen OpenAI CLIP ViT-B/32 image features, trained to
# separate dermoscopic images (incl. screenshots of them) from clinical/phone skin photos, acne,
# faces, everyday photos and screenshots. The DCG diagnostic model is not changed by this.
clip_model, _, clip_preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai", device="cpu")
clip_model.eval()
_gate = np.load("clip_gate.npz")
GATE_W = torch.from_numpy(_gate["w"]).float()
GATE_B = float(_gate["b"])
CLIP_THRESHOLD = float(_gate["threshold"])

@torch.no_grad()
def skin_lesion_score(pil_img):
    f = clip_model.encode_image(clip_preprocess(pil_img).unsqueeze(0)).float()[0]
    f = f / f.norm()
    return float(torch.sigmoid(f @ GATE_W + GATE_B).item())

def _path_of(f):
    return f if isinstance(f, str) else getattr(f, "name", None) or f.get("path")

def trim_borders(img, tol=18):
    """Cut plain page/UI margins (e.g. from screenshots). Only trims a near-uniform border matching the corner colour."""
    bg = Image.new("RGB", img.size, img.getpixel((0, 0)))
    diff = ImageChops.difference(img, bg).convert("L").point(lambda p: 255 if p > tol else 0)
    box = diff.getbbox()
    if not box:
        return img
    w, h = img.size
    bw, bh = box[2] - box[0], box[3] - box[1]
    # Leave the image alone if almost nothing would be removed, or if the "content" left would be tiny.
    if bw * bh > 0.97 * w * h or bw * bh < 0.15 * w * h:
        return img
    return img.crop(box)

def dihedral_views(t):
    """8 views: 4 rotations x horizontal flip. Dermoscopy has no 'up', so all 8 are valid."""
    views = []
    for flip in (False, True):
        x = torch.flip(t, dims=[2]) if flip else t
        for k in range(4):
            views.append(torch.rot90(x, k, dims=[1, 2]))
    return views

def predict_uploaded_images(files):
    """Uploads: CLIP domain gate first, then the frozen DCG model on accepted images. Nothing is stored."""
    start = time.perf_counter()
    if not files:
        return {"rejected": True, "message": "No image received.", "images": [], "probabilities": {}}
    if not isinstance(files, list):
        files = [files]

    infos, accepted = [], []
    for f in files[:8]:
        path = _path_of(f)
        name = os.path.basename(path)
        try:
            img = trim_borders(Image.open(path).convert("RGB"))
        except Exception:
            infos.append({"filename": name, "skin_score": 0.0, "accepted": False})
            continue
        score = skin_lesion_score(img)
        ok = score >= CLIP_THRESHOLD
        infos.append({"filename": name, "skin_score": round(score, 4), "accepted": ok})
        if ok:
            accepted.append((len(infos) - 1, img))

    if not accepted:
        return {
            "rejected": True,
            "message": "Not a dermoscopic image: please upload a dermatoscope image of a skin lesion. Ordinary phone photos of skin, acne or rashes are outside what this model was trained on.",
            "images": infos,
            "probabilities": {},
        }

    # 8-view flip/rotate averaging per uploaded image (uploads only; the test-set mode is unchanged).
    views = [v for _, img in accepted for v in dihedral_views(val_tf(img))]
    gpu_start = time.perf_counter()
    view_probs = gpu_inference(torch.stack(views))
    gpu_ms = (time.perf_counter() - gpu_start) * 1000
    probs_matrix = view_probs.reshape(len(accepted), 8, NC).mean(axis=1)

    for row, (idx, _) in zip(probs_matrix, accepted):
        k = int(row.argmax())
        infos[idx]["predicted_pathology"] = DX_MAPPING[CLASS_NAMES[k]]
        infos[idx]["confidence"] = float(row[k])

    avg = np.mean(probs_matrix, axis=0)
    top = int(np.argmax(avg))
    return {
        "rejected": False,
        "predicted_pathology": DX_MAPPING[CLASS_NAMES[top]],
        "probabilities": {CLASS_NAMES[i].upper(): float(avg[i]) for i in range(NC)},
        "images": infos,
        "latency_ms": round((time.perf_counter() - start) * 1000, 2),
        "gpu_ms": round(gpu_ms, 2),
    }


# ══════════════════════════════ 3c. THUMBNAILS FOR THE REACT LESION BROWSER ══════════════════════════════
@lru_cache(maxsize=6000)
def _thumb(path, size):
    img = Image.open(path).convert("RGB")
    img.thumbnail((size, size))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=75)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")

def get_lesion_thumbnails(lesion_ids, size=160):
    """API: lesion_ids is a comma-separated list (max 48). Returns {id: {dx, label, images:[{image_id, thumb}]}}."""
    try:
        size = max(64, min(int(size), 600))
    except Exception:
        size = 160
    ids = [i.strip() for i in str(lesion_ids or "").split(",") if i.strip()][:48]
    out = {}
    for lid in ids:
        data = lesion_groups.get(lid)
        if not data:
            continue
        out[lid] = {
            "dx": data["dx"],
            "label": DX_MAPPING.get(data["dx"], data["dx"].upper()),
            "images": [{"image_id": iid, "thumb": _thumb(p, size)} for p, iid in zip(data["paths"], data["image_ids"])],
        }
    return out

# ══════════════════════════════ 4. UI INTERFACE & API ENDPOINTS ══════════════════════════════
with gr.Blocks(title="Moiz-v1 Test Set Verification Dashboard") as demo:
    gr.Markdown("# 🔬 Moiz-v1 Test Set Evaluation & Multi-Instance Audit Dashboard")

    with gr.Row():
        with gr.Column(scale=1):
            lesion_dropdown = gr.Dropdown(
                choices=dropdown_choices, 
                value=dropdown_choices[0][1] if dropdown_choices else None, 
                label="Available Test Targets (Sorted by Disease Class)"
            )
            inspect_btn = gr.Button("🔍 Run Diagnostic Audit", variant="primary")
            
            true_label_box = gr.Textbox(label="True Mapped Pathology Label")
            status_box = gr.Textbox(label="Verification Output Summary")
            latency_box = gr.Textbox(label="Inference Benchmark Latency")
            summary_box = gr.Textbox(label="Core Aggregation Metrics", lines=6)

        with gr.Column(scale=2):
            gallery = gr.Gallery(label="Extracted Lesion Image Instances", columns=2, height="auto")
            prob_label = gr.Label(num_top_classes=7, label="Fused Probability Vector Output")

    json_payload_output = gr.JSON(visible=False)
    catalog_json = gr.JSON(visible=False)
    catalog_btn = gr.Button("Get Catalog", visible=False)
    
    catalog_btn.click(fn=get_grouped_lesions, outputs=[catalog_json], api_name="get_grouped_lesions")

    upload_files = gr.File(file_count="multiple", file_types=["image"], visible=False)
    upload_json = gr.JSON(visible=False)
    upload_btn = gr.Button("Predict uploads", visible=False)
    thumb_ids = gr.Textbox(visible=False)
    thumb_size = gr.Number(value=160, visible=False)
    thumb_json = gr.JSON(visible=False)
    thumb_btn = gr.Button("Thumbnails", visible=False)
    thumb_btn.click(fn=get_lesion_thumbnails, inputs=[thumb_ids, thumb_size], outputs=[thumb_json], api_name="get_lesion_thumbnails")

    upload_btn.click(fn=predict_uploaded_images, inputs=[upload_files], outputs=[upload_json], api_name="predict_uploaded_images")

    inspect_btn.click(
        fn=evaluate_test_lesion,
        inputs=[lesion_dropdown],
        outputs=[gallery, status_box, true_label_box, prob_label, summary_box, latency_box, json_payload_output],
        api_name="evaluate_test_lesion"
    )

if __name__ == "__main__":
    demo.launch()