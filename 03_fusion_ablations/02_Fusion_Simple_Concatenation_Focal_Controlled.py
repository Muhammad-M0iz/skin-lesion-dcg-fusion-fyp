"""
FYP Step 2: Controlled Ablation — Simple Concatenation + Soft-Target Focal Loss
Exact same setup as 07_Fusion_Enhanced_DCG_Focal_Loss_FINAL.ipynb
(ConvNeXt-Small + ViT-S/16, 448x448, Soft-Target Focal Loss gamma=2.0,
Mixup/CutMix, EMA 0.999, AdamW differential LRs, seed 42, 40-view TTA),
changing ONLY the fusion mechanism from DCG to Simple Concatenation.
"""
import os, glob, json, time, random, warnings, sys
import numpy as np
import pandas as pd
from PIL import Image

import timm
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torchvision import transforms
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, seaborn as sns
from timm.data import Mixup
from timm.utils import ModelEmaV2

warnings.filterwarnings("ignore")
def log(m): print(m, flush=True)

SEED = 42
random.seed(SEED); np.random.seed(SEED)
torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.benchmark = True

device = "cuda" if torch.cuda.is_available() else "cpu"
DATA_DIR = sys.argv[1] if len(sys.argv) > 1 else "/content/ham10000"
OUT_DIR = sys.argv[2] if len(sys.argv) > 2 else "/content/fyp_out"
os.makedirs(OUT_DIR, exist_ok=True)

IMG_SIZE = 448
BATCH_SIZE = 16
ACCUM_STEPS = 4
EPOCHS = 60
PATIENCE = 15
MIN_DELTA = 1e-4

VIT_LR = 1e-5
CNN_LR = 3e-5
HEAD_LR = 5e-4

CLASS_NAMES = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
C2I = {c: i for i, c in enumerate(CLASS_NAMES)}
NC = 7

CSV = glob.glob(os.path.join(DATA_DIR, "**/HAM10000_metadata.csv"), recursive=True)[0]
ham = pd.read_csv(CSV)
img_map = {os.path.splitext(os.path.basename(x))[0]: x for x in glob.glob(os.path.dirname(CSV) + "/**/*.jpg", recursive=True)}
ham["path"] = ham["image_id"].map(img_map)
ham = ham.dropna(subset=["path"]).reset_index(drop=True)

g1 = GroupShuffleSplit(1, train_size=0.8, random_state=SEED)
ti, xi = next(g1.split(ham, groups=ham["lesion_id"]))
train_df = ham.iloc[ti].copy().reset_index(drop=True)
tmp = ham.iloc[xi].copy()
g2 = GroupShuffleSplit(1, test_size=0.5, random_state=SEED)
vi, ei = next(g2.split(tmp, groups=tmp["lesion_id"]))
val_df = tmp.iloc[vi].copy().reset_index(drop=True)
test_df = tmp.iloc[ei].copy().reset_index(drop=True)
log(f"Split -> Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

Mn, Sd = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
train_tf = transforms.Compose([
    transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
    transforms.RandomRotation(90), transforms.RandomResizedCrop(IMG_SIZE, scale=(0.6, 1.0), ratio=(0.8, 1.2)),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
    transforms.RandomAffine(degrees=0, shear=15),
    transforms.ToTensor(), transforms.Normalize(Mn, Sd),
    transforms.RandomErasing(p=0.25, scale=(0.02, 0.25))
])
val_tf = transforms.Compose([transforms.Resize(IMG_SIZE + 32), transforms.CenterCrop(IMG_SIZE), transforms.ToTensor(), transforms.Normalize(Mn, Sd)])

class ProcessTenCrop:
    def __init__(self, mean, std):
        self.totensor = transforms.ToTensor(); self.norm = transforms.Normalize(mean, std)
    def __call__(self, crops):
        return torch.stack([self.norm(self.totensor(c)) for c in crops])

tta_10 = transforms.Compose([transforms.Resize(IMG_SIZE + 32), transforms.TenCrop(IMG_SIZE), ProcessTenCrop(Mn, Sd)])

class CleanDS(Dataset):
    def __init__(self, d, tf):
        self.df = d.reset_index(drop=True); self.tf = tf
        self.labels = np.array([C2I[x] for x in self.df["dx"]])
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        img = Image.open(self.df.iloc[i]["path"]).convert("RGB")
        return self.tf(img), self.labels[i], self.df.iloc[i]["lesion_id"]

train_ds = CleanDS(train_df, train_tf)
val_ds = CleanDS(val_df, val_tf)

cc = np.bincount(train_ds.labels, minlength=NC).astype(np.float32)
sw = 1.0 / cc[train_ds.labels]
sampler = WeightedRandomSampler(torch.from_numpy(sw).double(), len(train_ds), True)

_kw = dict(num_workers=4, pin_memory=True, persistent_workers=True)
train_ld = DataLoader(train_ds, BATCH_SIZE, sampler=sampler, drop_last=True, **_kw)
val_ld = DataLoader(val_ds, BATCH_SIZE * 2, shuffle=False, **_kw)

class SimpleConcatFusion(nn.Module):
    def __init__(self, num_classes=NC, embed_dim=512):
        super().__init__()
        self.vit = timm.create_model("vit_small_patch16_224", pretrained=True, img_size=IMG_SIZE, num_classes=0)
        self.cnn = timm.create_model("convnext_small", pretrained=True, num_classes=0)
        self.vit_proj = nn.Sequential(nn.Linear(384, embed_dim), nn.LayerNorm(embed_dim))
        self.cnn_proj = nn.Sequential(nn.Linear(768, embed_dim), nn.LayerNorm(embed_dim))
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(embed_dim * 2, num_classes)
        )
    def forward(self, x):
        v_alg = self.vit_proj(self.vit(x))
        c_alg = self.cnn_proj(self.cnn(x))
        return self.classifier(torch.cat([v_alg, c_alg], dim=1))

class SoftTargetFocalLoss(nn.Module):
    def __init__(self, gamma=2.0):
        super().__init__(); self.gamma = gamma
    def forward(self, x, target):
        probs = F.softmax(x, dim=-1)
        log_probs = F.log_softmax(x, dim=-1)
        focal_weight = torch.pow(1.0 - probs, self.gamma)
        return torch.sum(-target * focal_weight * log_probs, dim=-1).mean()

log("\n" + "=" * 60 + "\n  STEP 2: SIMPLE CONCATENATION + FOCAL LOSS (448x448)\n" + "=" * 60)
model = SimpleConcatFusion(num_classes=NC).to(device)
mixup_fn = Mixup(mixup_alpha=0.2, cutmix_alpha=1.0, prob=0.5, switch_prob=0.5, mode="batch", label_smoothing=0.1, num_classes=NC)
focal_loss_fn = SoftTargetFocalLoss(gamma=2.0)

vit_params = [p for n, p in model.named_parameters() if "vit" in n and p.requires_grad]
cnn_params = [p for n, p in model.named_parameters() if "cnn" in n and p.requires_grad]
head_params = [p for n, p in model.named_parameters() if "vit" not in n and "cnn" not in n and p.requires_grad]

opt = optim.AdamW([
    {"params": vit_params, "lr": VIT_LR},
    {"params": cnn_params, "lr": CNN_LR},
    {"params": head_params, "lr": HEAD_LR},
], weight_decay=0.05)

sch = SequentialLR(opt, [LinearLR(opt, 0.01, 1.0, total_iters=2), CosineAnnealingLR(opt, T_max=EPOCHS - 2, eta_min=1e-6)], milestones=[2])
scaler = torch.amp.GradScaler("cuda")
ema = ModelEmaV2(model, decay=0.999, device=device)

best_path = os.path.join(OUT_DIR, "concat_focal_best.pt")
best_f1, best_ep, stale = -1.0, 0, 0
TB = len(train_ld)
history = []

for ep in range(1, EPOCHS + 1):
    t0 = time.time(); model.train()
    opt.zero_grad(set_to_none=True)
    for i, (x, y, _) in enumerate(train_ld):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        x_m, tgt = mixup_fn(x, y)
        with torch.amp.autocast("cuda"):
            logits = model(x_m)
            loss = focal_loss_fn(logits, tgt) / ACCUM_STEPS
        scaler.scale(loss).backward()
        if (i + 1) % ACCUM_STEPS == 0 or (i + 1) == TB:
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            opt.zero_grad(set_to_none=True)
            ema.update(model)
    sch.step()

    ema.module.eval(); ap, al = [], []
    with torch.no_grad():
        for x, y, _ in val_ld:
            x = x.to(device, non_blocking=True)
            with torch.amp.autocast("cuda"):
                logits = ema.module(x)
            ap.extend(logits.argmax(1).cpu().numpy()); al.extend(y.numpy())
    val_acc = accuracy_score(al, ap)
    _, _, val_f1, _ = precision_recall_fscore_support(al, ap, average="macro", zero_division=0)
    dt = time.time() - t0
    history.append({"epoch": ep, "val_acc": float(val_acc), "val_f1": float(val_f1), "sec": float(dt)})
    log(f"  [EP {ep:02d}/{EPOCHS}] Val Acc: {val_acc:.4f} | Val F1: {val_f1:.4f} | {dt:.0f}s")
    if val_f1 > best_f1 + MIN_DELTA:
        best_f1 = val_f1; best_ep = ep; stale = 0
        torch.save({"model_state": ema.module.state_dict(), "best_epoch": ep, "best_val_f1": float(val_f1)}, best_path)
        log("    *BEST CONCAT+FOCAL MODEL SAVED*")
    else:
        stale += 1
        if stale >= PATIENCE:
            log("  EarlyStop triggered!"); break

log("\n" + "=" * 60 + "\n  INFERENCE: 40-VIEW TTA (IMAGE & LESION LEVEL)\n" + "=" * 60)
model.load_state_dict(torch.load(best_path, map_location=device)["model_state"])
model.eval()

tta_ld = DataLoader(CleanDS(test_df, tta_10), batch_size=16, shuffle=False, num_workers=4, pin_memory=True)
probs_all, labs_all, lesion_ids = [], [], []
with torch.no_grad():
    for crops, y, l_ids in tta_ld:
        B = crops.size(0)
        bl = torch.zeros(B, NC, device=device)
        for ci in range(10):
            c = crops[:, ci].to(device, non_blocking=True)
            for ff in [lambda x: x, lambda x: torch.flip(x, [3]), lambda x: torch.flip(x, [2]), lambda x: torch.flip(x, [2, 3])]:
                xa = ff(c)
                with torch.amp.autocast("cuda"):
                    bl += F.softmax(model(xa).float(), 1)
        probs_all.append((bl / 40.0).cpu()); labs_all.append(y); lesion_ids.extend(l_ids)

probs = torch.cat(probs_all, 0).numpy()
labs = torch.cat(labs_all, 0).numpy()
preds = probs.argmax(1)

img_acc = accuracy_score(labs, preds)
img_p, img_r, img_f1, _ = precision_recall_fscore_support(labs, preds, average="macro", zero_division=0)
log(f"\n[IMAGE-LEVEL METRICS] Acc: {img_acc:.4f} | Macro-P: {img_p:.4f} | Macro-R: {img_r:.4f} | Macro-F1: {img_f1:.4f}")
log(classification_report(labs, preds, target_names=CLASS_NAMES, zero_division=0))

eval_df = pd.DataFrame(probs, columns=CLASS_NAMES)
eval_df["lesion_id"] = lesion_ids; eval_df["true_target"] = labs
lesion_grouped = eval_df.groupby("lesion_id")[CLASS_NAMES].mean()
lt = eval_df.groupby("lesion_id")["true_target"].first().loc[lesion_grouped.index].values
lp = lesion_grouped[CLASS_NAMES].values.argmax(axis=1)

lacc = accuracy_score(lt, lp)
l_p, l_r, lf1, _ = precision_recall_fscore_support(lt, lp, average="macro", zero_division=0)
log(f"\n[LESION-LEVEL METRICS] Acc: {lacc:.4f} | Macro-P: {l_p:.4f} | Macro-R: {l_r:.4f} | Macro-F1: {lf1:.4f}")
rep_dict = classification_report(lt, lp, target_names=CLASS_NAMES, zero_division=0, output_dict=True)
log(classification_report(lt, lp, target_names=CLASS_NAMES, zero_division=0))

lesion_out = lesion_grouped.copy()
lesion_out["true_target"] = lt; lesion_out["pred_target"] = lp; lesion_out["correct"] = (lt == lp).astype(int)
lesion_out.to_csv(os.path.join(OUT_DIR, "concat_focal_test_lesion_preds.csv"))

cm = confusion_matrix(lt, lp)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
plt.title(f"Simple Concatenation + Focal Loss (Lesion Acc={lacc:.4f})")
plt.ylabel("True Label"); plt.xlabel("Predicted Label"); plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "cm_concat_focal.png"), dpi=150)

res = {
    "model": "SimpleConcatFusion + SoftTargetFocalLoss (448x448)",
    "best_epoch": best_ep, "stopped_epoch": ep, "best_val_f1": float(best_f1),
    "image_level": {"acc": float(img_acc), "macro_p": float(img_p), "macro_r": float(img_r), "macro_f1": float(img_f1)},
    "lesion_level": {"acc": float(lacc), "macro_p": float(l_p), "macro_r": float(l_r), "macro_f1": float(lf1)},
    "per_class_lesion": {c: rep_dict[c] for c in CLASS_NAMES},
    "history": history,
}
with open(os.path.join(OUT_DIR, "step2_concat_focal_results.json"), "w") as f:
    json.dump(res, f, indent=2)
log("Saved step2_concat_focal_results.json! DONE.")
