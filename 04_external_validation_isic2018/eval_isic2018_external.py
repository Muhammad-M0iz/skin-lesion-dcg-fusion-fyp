"""
FYP Step 5: External Validation on ISIC 2018 Task 3 Test Set (1,512 images, 7 classes)
Evaluates the frozen V45 Enhanced DCG checkpoint (ConvNeXt-Small + ViT-S/16, 448x448)
from afifa44/dcn-highres/versions/2 with exact 40-view TTA (zero retraining).
"""
import os, glob, json, time, random, shutil, subprocess, sys, warnings
import numpy as np
import pandas as pd
from PIL import Image

warnings.filterwarnings("ignore")
def log(m): print(m, flush=True)

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "timm", "kagglehub"], check=True)
import timm, kagglehub
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, seaborn as sns

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"

IMG_SIZE = 448
CLASS_NAMES = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
COL_MAP = {'AKIEC': 'akiec', 'BCC': 'bcc', 'BKL': 'bkl', 'DF': 'df', 'MEL': 'mel', 'NV': 'nv', 'VASC': 'vasc'}
C2I = {c: i for i, c in enumerate(CLASS_NAMES)}
NC = 7
Mn, Sd = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

OUT_DIR = "/content/fyp_ext_out"
os.makedirs(OUT_DIR, exist_ok=True)

log("Downloading V45 checkpoint (afifa44/dcn-highres/versions/2)...")
w_dir = kagglehub.dataset_download("afifa44/dcn-highres/versions/2")
ckpt = glob.glob(os.path.join(w_dir, "**/*.pt"), recursive=True)[0]
log(f"Checkpoint: {ckpt}")

log("Downloading ISIC 2018 Task 3 Test Set (muhammadmoiz300/isic-task-3-moiz300)...")
ext_dir = kagglehub.dataset_download("muhammadmoiz300/isic-task-3-moiz300")
gt_csv = glob.glob(os.path.join(ext_dir, "**/*GroundTruth*.csv"), recursive=True)[0]
gt = pd.read_csv(gt_csv)
id_col = "image" if "image" in gt.columns else "image_id"
gt["image_id"] = gt[id_col].astype(str)

# Map one-hot columns to class index
one_hot_cols = [c for c in ["AKIEC", "BCC", "BKL", "DF", "MEL", "NV", "VASC"] if c in gt.columns]
if len(one_hot_cols) == 7:
    gt["dx"] = gt[one_hot_cols].idxmax(axis=1).map(COL_MAP)
else:
    gt["dx"] = gt["dx"].str.lower()

imgs = glob.glob(os.path.join(ext_dir, "**/*.jpg"), recursive=True)
img_map = {os.path.splitext(os.path.basename(x))[0]: x for x in imgs}
gt["path"] = gt["image_id"].map(img_map)
ext_df = gt.dropna(subset=["path", "dx"]).reset_index(drop=True)
log(f"Resolved ISIC 2018 External Test Set: {len(ext_df)} images")
log(str(ext_df["dx"].value_counts()))

class ProcessTenCrop:
    def __init__(self, m, s): self.t = transforms.ToTensor(); self.n = transforms.Normalize(m, s)
    def __call__(self, cr): return torch.stack([self.n(self.t(c)) for c in cr])

tta_10 = transforms.Compose([transforms.Resize(IMG_SIZE + 32), transforms.TenCrop(IMG_SIZE), ProcessTenCrop(Mn, Sd)])

class ExtDS(Dataset):
    def __init__(self, d, tf):
        self.df = d.reset_index(drop=True); self.tf = tf
        self.labels = np.array([C2I[x] for x in self.df["dx"]])
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        return self.tf(Image.open(self.df.iloc[i]["path"]).convert("RGB")), self.labels[i]

class DynamicChannelGating(nn.Module):
    def __init__(self, num_classes=NC, embed_dim=512):
        super().__init__()
        self.vit = timm.create_model("vit_small_patch16_224", pretrained=False, img_size=IMG_SIZE, num_classes=0)
        self.cnn = timm.create_model("convnext_small", pretrained=False, num_classes=0)
        self.vit_proj = nn.Sequential(nn.Linear(384, embed_dim), nn.LayerNorm(embed_dim))
        self.cnn_proj = nn.Sequential(nn.Linear(768, embed_dim), nn.LayerNorm(embed_dim))
        self.gate_generator = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim // 4), nn.GELU(),
            nn.Linear(embed_dim // 4, embed_dim), nn.Sigmoid()
        )
        self.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(embed_dim, num_classes))
    def forward(self, x):
        v_alg = self.vit_proj(self.vit(x))
        c_alg = self.cnn_proj(self.cnn(x))
        Z = self.gate_generator(torch.cat([v_alg, c_alg], dim=1))
        return self.classifier((Z * v_alg) + ((1.0 - Z) * c_alg))

model = DynamicChannelGating().to(device)
raw = torch.load(ckpt, map_location=device)
model.load_state_dict(raw["model_state"] if "model_state" in raw else raw, strict=True)
model.eval()
log("Loaded frozen V45 Enhanced DCG checkpoint!")

t0 = time.time()
ld = DataLoader(ExtDS(ext_df, tta_10), batch_size=16, shuffle=False, num_workers=4, pin_memory=True)
probs_all, labs_all = [], []
flips = [lambda x: x, lambda x: torch.flip(x, [3]), lambda x: torch.flip(x, [2]), lambda x: torch.flip(x, [2, 3])]
with torch.no_grad():
    for crops, y in ld:
        B = crops.size(0)
        bl = torch.zeros(B, NC, device=device)
        for ci in range(10):
            c = crops[:, ci].to(device, non_blocking=True)
            for ff in flips:
                with torch.amp.autocast("cuda"):
                    bl += F.softmax(model(ff(c)).float(), dim=1)
        probs_all.append((bl / 40.0).cpu()); labs_all.append(y)

probs = torch.cat(probs_all, 0).numpy()
labs = torch.cat(labs_all, 0).numpy()
preds = probs.argmax(1)

acc = accuracy_score(labs, preds)
bacc = balanced_accuracy_score(labs, preds)
mp, mr, mf1, _ = precision_recall_fscore_support(labs, preds, average="macro", zero_division=0)
rep = classification_report(labs, preds, target_names=CLASS_NAMES, zero_division=0, output_dict=True)

log(f"\n[EXTERNAL VALIDATION: ISIC 2018 TASK 3 (N={len(labs)})] ({time.time()-t0:.1f}s)")
log(f"Accuracy: {acc*100:.2f}% | Balanced Acc: {bacc*100:.2f}% | Macro-P: {mp*100:.2f}% | Macro-R: {mr*100:.2f}% | Macro-F1: {mf1*100:.2f}%\n")
log(classification_report(labs, preds, target_names=CLASS_NAMES, zero_division=0))

cm = confusion_matrix(labs, preds)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
plt.title(f"External Validation: ISIC 2018 Task 3 (N={len(labs)}, Acc={acc*100:.2f}%)")
plt.ylabel("True Label"); plt.xlabel("Predicted Label"); plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "cm_v45_isic2018_external.png"), dpi=150)

res = {
    "dataset": "ISIC 2018 Task 3 Test Set",
    "n_images": int(len(labs)),
    "acc": float(acc), "balanced_acc": float(bacc),
    "macro_p": float(mp), "macro_r": float(mr), "macro_f1": float(mf1),
    "per_class": {c: rep[c] for c in CLASS_NAMES},
}
with open(os.path.join(OUT_DIR, "step5_isic2018_results.json"), "w") as f:
    json.dump(res, f, indent=2)
log("Saved step5_isic2018_results.json! DONE.")
