"""
FYP Step 1 + Step 4:
1. Evaluate V45 Enhanced DCG checkpoint (ConvNeXt-Small + ViT-S/16, 448x448)
   on HAM10000 test set (both Image-Level and Lesion-Level, 40-view TTA).
2. Compute per-class gate Z statistics + stream-zeroing ablation.
3. Step 4: Fit post-hoc temperature scaling (T) on val set -> evaluate ECE/NLL/Brier on test.
4. Step 4: Fit melanoma operating thresholds on val lesions -> evaluate sensitivity/specificity on test.
"""
import os, glob, json, time, random, warnings, sys
import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import minimize_scalar
from scipy.stats import f_oneway

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix, roc_auc_score

warnings.filterwarnings("ignore")
def log(m): print(m, flush=True)

SEED = 42
random.seed(SEED); np.random.seed(SEED)
torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"

IMG_SIZE = 448
CLASS_NAMES = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
C2I = {c: i for i, c in enumerate(CLASS_NAMES)}
NC = 7
Mn, Sd = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

CKPT_PATH = sys.argv[1] if len(sys.argv) > 1 else "/content/v45_ckpt.pt"
DATA_DIR = sys.argv[2] if len(sys.argv) > 2 else "/content/ham10000"
OUT_DIR = sys.argv[3] if len(sys.argv) > 3 else "/content/fyp_out"
os.makedirs(OUT_DIR, exist_ok=True)

# 1. Exact lesion-grouped split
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
log(f"Split -> Train: {len(train_df)} | Val: {len(val_df)} ({val_df['lesion_id'].nunique()} lesions) | Test: {len(test_df)} ({test_df['lesion_id'].nunique()} lesions)")

class ProcessTenCrop:
    def __init__(self, mean, std):
        self.totensor = transforms.ToTensor()
        self.norm = transforms.Normalize(mean, std)
    def __call__(self, crops):
        return torch.stack([self.norm(self.totensor(c)) for c in crops])

tta_10 = transforms.Compose([
    transforms.Resize(IMG_SIZE + 32),
    transforms.TenCrop(IMG_SIZE),
    ProcessTenCrop(Mn, Sd)
])

val_tf = transforms.Compose([
    transforms.Resize(IMG_SIZE + 32),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(Mn, Sd)
])

class CleanDS(Dataset):
    def __init__(self, d, tf):
        self.df = d.reset_index(drop=True); self.tf = tf
        self.labels = np.array([C2I[x] for x in self.df["dx"]])
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        img = Image.open(self.df.iloc[i]["path"]).convert("RGB")
        return self.tf(img), self.labels[i], self.df.iloc[i]["lesion_id"], self.df.iloc[i]["image_id"]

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

    def forward(self, x, zero_stream=None, return_gate=False):
        v_alg = self.vit_proj(self.vit(x))
        c_alg = self.cnn_proj(self.cnn(x))
        Z = self.gate_generator(torch.cat([v_alg, c_alg], dim=1))
        if zero_stream == "vit":
            v_alg = torch.zeros_like(v_alg)
        elif zero_stream == "cnn":
            c_alg = torch.zeros_like(c_alg)
        fused = (Z * v_alg) + ((1.0 - Z) * c_alg)
        logits = self.classifier(fused)
        if return_gate:
            return logits, Z
        return logits

log(f"Loading checkpoint: {CKPT_PATH}")
raw = torch.load(CKPT_PATH, map_location="cpu")
state = raw["model_state"] if isinstance(raw, dict) and "model_state" in raw else raw
model = DynamicChannelGating().to(device)
model.load_state_dict(state, strict=True)
model.eval()
log("Checkpoint loaded successfully (strict=True)!")

def run_40view(df, zero_stream=None, collect_logits=False):
    ld = DataLoader(CleanDS(df, tta_10), batch_size=16, shuffle=False, num_workers=4, pin_memory=True)
    probs_all, logits_views_all, labs_all, lids, iids = [], [], [], [], []
    with torch.no_grad():
        for crops, y, l_ids, img_ids in ld:
            B = crops.size(0)
            bl = torch.zeros(B, NC, device=device)
            view_logits = [] if collect_logits else None
            for ci in range(10):
                c = crops[:, ci].to(device, non_blocking=True)
                for ff in [lambda x: x, lambda x: torch.flip(x, [3]), lambda x: torch.flip(x, [2]), lambda x: torch.flip(x, [2, 3])]:
                    xa = ff(c)
                    with torch.amp.autocast("cuda"):
                        lg = model(xa, zero_stream=zero_stream)
                        bl += F.softmax(lg.float(), 1)
                        if collect_logits:
                            view_logits.append(lg.float().cpu())
            probs_all.append((bl / 40.0).cpu())
            if collect_logits:
                logits_views_all.append(torch.stack(view_logits, dim=1))  # [B, 40, 7]
            labs_all.append(y)
            lids.extend(l_ids); iids.extend(img_ids)
    probs = torch.cat(probs_all, 0).numpy()
    labs = torch.cat(labs_all, 0).numpy()
    logits_views = torch.cat(logits_views_all, 0) if collect_logits else None
    return probs, labs, lids, iids, logits_views

def compute_ece(probs, labels, n_bins=15):
    confs = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    accs = (preds == labels).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (confs > bins[i]) & (confs <= bins[i + 1]) if i > 0 else (confs >= bins[i]) & (confs <= bins[i + 1])
        if m.sum() > 0:
            ece += (m.sum() / len(labels)) * abs(accs[m].mean() - confs[m].mean())
    return float(ece)

def compute_nll_brier(probs, labels):
    eps = 1e-12
    p = np.clip(probs, eps, 1.0)
    nll = float(-np.mean(np.log(p[np.arange(len(labels)), labels])))
    oh = np.eye(NC)[labels]
    brier = float(np.mean(np.sum((probs - oh) ** 2, axis=1)))
    return nll, brier

# --- A. Full 40-view evaluation on Test Set ---
t0 = time.time()
log("\nRunning 40-view TTA on TEST set...")
test_probs, test_labs, test_lids, test_iids, test_logits_40 = run_40view(test_df, collect_logits=True)
log(f"Test 40-view done in {time.time()-t0:.1f}s")

img_preds = test_probs.argmax(1)
img_acc = accuracy_score(test_labs, img_preds)
img_p, img_r, img_f1, _ = precision_recall_fscore_support(test_labs, img_preds, average="macro", zero_division=0)
log(f"\n[IMAGE-LEVEL TEST METRICS] Acc: {img_acc:.4f} | Macro-P: {img_p:.4f} | Macro-R: {img_r:.4f} | Macro-F1: {img_f1:.4f}")
log(classification_report(test_labs, img_preds, target_names=CLASS_NAMES, zero_division=0))

eval_df = pd.DataFrame(test_probs, columns=CLASS_NAMES)
eval_df["lesion_id"] = test_lids
eval_df["image_id"] = test_iids
eval_df["true_target"] = test_labs
eval_df.to_csv(os.path.join(OUT_DIR, "v45_dcg_test_image_preds.csv"), index=False)

lesion_grouped = eval_df.groupby("lesion_id")[CLASS_NAMES].mean()
lt = eval_df.groupby("lesion_id")["true_target"].first().loc[lesion_grouped.index].values
lp = lesion_grouped[CLASS_NAMES].values.argmax(axis=1)
lacc = accuracy_score(lt, lp)
l_p, l_r, lf1, _ = precision_recall_fscore_support(lt, lp, average="macro", zero_division=0)
log(f"\n[LESION-LEVEL TEST METRICS] Acc: {lacc:.4f} | Macro-P: {l_p:.4f} | Macro-R: {l_r:.4f} | Macro-F1: {lf1:.4f}")
log(classification_report(lt, lp, target_names=CLASS_NAMES, zero_division=0))

lesion_out = lesion_grouped.copy()
lesion_out["true_target"] = lt
lesion_out["pred_target"] = lp
lesion_out["correct"] = (lt == lp).astype(int)
lesion_out.to_csv(os.path.join(OUT_DIR, "v45_dcg_test_lesion_preds.csv"))

# --- B. Gate Z statistics (center crop on test images, aggregated by lesion) ---
log("\nComputing test-set Gate Z statistics...")
val_ld_test = DataLoader(CleanDS(test_df, val_tf), batch_size=32, shuffle=False, num_workers=4, pin_memory=True)
z_means, z_stds, z_lids = [], [], []
with torch.no_grad():
    for x, y, l_ids, _ in val_ld_test:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda"):
            _, Z = model(x, return_gate=True)
        z_means.extend(Z.float().mean(dim=1).cpu().numpy())
        z_stds.extend(Z.float().std(dim=1).cpu().numpy())
        z_lids.extend(l_ids)
z_df = pd.DataFrame({"lesion_id": z_lids, "z_mean": z_means, "z_std": z_stds}).groupby("lesion_id").mean().loc[lesion_grouped.index]
z_df["pred_class"] = [CLASS_NAMES[i] for i in lp]
groups = [g["z_mean"].values for _, g in z_df.groupby("pred_class")]
f_stat, p_val = f_oneway(*groups)
gate_by_class = {}
for cls, g in z_df.groupby("pred_class"):
    gate_by_class[cls] = {"n": int(len(g)), "mean_z": float(g["z_mean"].mean()), "sd_z": float(g["z_mean"].std(ddof=1) if len(g) > 1 else 0.0), "mean_channel_sd": float(g["z_std"].mean())}
log(f"Gate Z overall mean={z_df['z_mean'].mean():.4f}, channel SD={z_df['z_std'].mean():.4f}, ANOVA F={f_stat:.2f}, p={p_val:.2e}")

# --- C. Stream-Zeroing Ablation at Inference ---
log("\nRunning stream-zeroing ablation on test set...")
stream_zero = {}
for zname in ["vit", "cnn"]:
    zp, zl, zlids, _, _ = run_40view(test_df, zero_stream=zname, collect_logits=False)
    zdf = pd.DataFrame(zp, columns=CLASS_NAMES); zdf["lesion_id"] = zlids; zdf["true_target"] = zl
    zg = zdf.groupby("lesion_id")[CLASS_NAMES].mean()
    zlt = zdf.groupby("lesion_id")["true_target"].first().loc[zg.index].values
    zlp = zg[CLASS_NAMES].values.argmax(1)
    za = accuracy_score(zlt, zlp)
    _, _, zf1, _ = precision_recall_fscore_support(zlt, zlp, average="macro", zero_division=0)
    stream_zero[zname] = {"lesion_acc": float(za), "lesion_f1": float(zf1)}
    log(f"  Zero {zname.upper()} stream -> Lesion Acc: {za:.4f} | Macro-F1: {zf1:.4f}")

# --- D. Step 4: Temperature Scaling & Melanoma Thresholds on Val Set ---
log("\nRunning 40-view TTA on VAL set for temperature scaling & melanoma thresholds...")
val_probs, val_labs, val_lids, _, val_logits_40 = run_40view(val_df, collect_logits=True)

def val_nll_for_T(T):
    scaled = F.softmax(val_logits_40 / T, dim=-1).mean(dim=1).numpy()
    nll, _ = compute_nll_brier(scaled, val_labs)
    return nll

res_T = minimize_scalar(val_nll_for_T, bounds=(0.1, 3.0), method="bounded")
best_T = float(res_T.x)
test_probs_cal = F.softmax(test_logits_40 / best_T, dim=-1).mean(dim=1).numpy()

ece_before = compute_ece(test_probs, test_labs)
nll_before, brier_before = compute_nll_brier(test_probs, test_labs)
ece_after = compute_ece(test_probs_cal, test_labs)
nll_after, brier_after = compute_nll_brier(test_probs_cal, test_labs)
acc_cal = accuracy_score(test_labs, test_probs_cal.argmax(1))
log(f"Temperature T = {best_T:.4f}")
log(f"  Image Test BEFORE: ECE={ece_before:.4f} | NLL={nll_before:.4f} | Brier={brier_before:.4f} | MeanConf={test_probs.max(1).mean():.4f} | Acc={img_acc:.4f}")
log(f"  Image Test AFTER : ECE={ece_after:.4f} | NLL={nll_after:.4f} | Brier={brier_after:.4f} | MeanConf={test_probs_cal.max(1).mean():.4f} | Acc={acc_cal:.4f}")

# Lesion-level calibration
eval_cal = pd.DataFrame(test_probs_cal, columns=CLASS_NAMES)
eval_cal["lesion_id"] = test_lids
lg_cal = eval_cal.groupby("lesion_id")[CLASS_NAMES].mean().loc[lesion_grouped.index].values
lece_before = compute_ece(lesion_grouped[CLASS_NAMES].values, lt)
lece_after = compute_ece(lg_cal, lt)
log(f"  Lesion Test ECE BEFORE={lece_before:.4f} -> AFTER={lece_after:.4f} | Acc AFTER={accuracy_score(lt, lg_cal.argmax(1)):.4f}")

# Melanoma threshold sweep (fitted on val lesions using uncalibrated lesion probs, also report AUC)
val_eval = pd.DataFrame(val_probs, columns=CLASS_NAMES)
val_eval["lesion_id"] = val_lids; val_eval["true_target"] = val_labs
val_lg = val_eval.groupby("lesion_id")[CLASS_NAMES].mean()
v_lt = val_eval.groupby("lesion_id")["true_target"].first().loc[val_lg.index].values
mel_idx = C2I["mel"]
v_mel_p = val_lg["mel"].values
v_is_mel = (v_lt == mel_idx).astype(int)
t_mel_p = lesion_grouped["mel"].values
t_is_mel = (lt == mel_idx).astype(int)
mel_auc = float(roc_auc_score(t_is_mel, t_mel_p))
log(f"\nMelanoma Lesion-Level ROC-AUC: {mel_auc:.4f}")

thresh_results = []
for target_sens in [0.80, 0.85, 0.90, 0.95]:
    pos_scores = np.sort(v_mel_p[v_is_mel == 1])
    # choose highest threshold achieving >= target_sens on val
    k = int(np.floor((1.0 - target_sens) * len(pos_scores)))
    k = max(0, min(k, len(pos_scores) - 1))
    thr = float(pos_scores[k])
    pred_pos = (t_mel_p >= thr)
    tp = int((pred_pos & (t_is_mel == 1)).sum())
    fn = int((~pred_pos & (t_is_mel == 1)).sum())
    fp = int((pred_pos & (t_is_mel == 0)).sum())
    tn = int((~pred_pos & (t_is_mel == 0)).sum())
    sens = tp / (tp + fn)
    spec = tn / (tn + fp)
    flagged = float(pred_pos.mean())
    row = {"target_val_sens": target_sens, "threshold": thr, "test_sens": sens, "tp": tp, "total_mel": tp + fn, "test_spec": spec, "pct_flagged": flagged}
    thresh_results.append(row)
    log(f"  Target {int(target_sens*100)}% -> thr={thr:.4f} | Test Sens={sens:.4f} ({tp}/{tp+fn}) | Spec={spec:.4f} | Flagged={flagged*100:.1f}%")

summary = {
    "checkpoint": CKPT_PATH,
    "image_level": {"acc": float(img_acc), "macro_p": float(img_p), "macro_r": float(img_r), "macro_f1": float(img_f1)},
    "lesion_level": {"acc": float(lacc), "macro_p": float(l_p), "macro_r": float(l_r), "macro_f1": float(lf1)},
    "gate_stats": {"overall_mean": float(z_df["z_mean"].mean()), "overall_channel_sd": float(z_df["z_std"].mean()), "anova_F": float(f_stat), "anova_p": float(p_val), "by_class": gate_by_class},
    "stream_zeroing": stream_zero,
    "calibration": {
        "temperature": best_T,
        "image_ece_before": ece_before, "image_ece_after": ece_after,
        "image_nll_before": nll_before, "image_nll_after": nll_after,
        "image_brier_before": brier_before, "image_brier_after": brier_after,
        "image_mean_conf_before": float(test_probs.max(1).mean()), "image_mean_conf_after": float(test_probs_cal.max(1).mean()),
        "image_acc_after": float(acc_cal),
        "lesion_ece_before": lece_before, "lesion_ece_after": lece_after,
    },
    "melanoma_auc": mel_auc,
    "melanoma_thresholds": thresh_results,
}
with open(os.path.join(OUT_DIR, "step1_step4_results.json"), "w") as f:
    json.dump(summary, f, indent=2)
log("\nSaved step1_step4_results.json! DONE.")
