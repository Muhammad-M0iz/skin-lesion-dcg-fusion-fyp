"""Train ConvNeXt-Femto on lesion-grouped HAM10000 splits and export ONNX for React Native."""

import glob
import io
import json
import os
import random
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnx
from onnxconverter_common import float16 as onnx_fp16
import onnxruntime as ort
import pandas as pd
from PIL import Image
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
import timm
from timm.data import Mixup
from timm.utils import ModelEmaV2
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SEED = 42
MODEL_NAME = "convnext_femto"
IMG_SIZE = 256
RESIZE_SIZE = 288
BATCH_SIZE = 64
EPOCHS = 45
PATIENCE = 12
MIN_DELTA = 1e-4

BACKBONE_LR = 1e-4
HEAD_LR = 5e-4
WEIGHT_DECAY = 0.05

CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
CLASS_FULL_NAMES = {
    "akiec": "Actinic keratoses and intraepithelial carcinoma",
    "bcc": "Basal cell carcinoma",
    "bkl": "Benign keratosis-like lesions",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic nevi",
    "vasc": "Vascular lesions",
}
C2I = {c: i for i, c in enumerate(CLASS_NAMES)}
NC = len(CLASS_NAMES)

SPLIT_DIR = "/content/splits"
OUT_DIR = "/content/mobile_femto_out"
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def log(msg: str) -> None:
    print(msg, flush=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


class InMemoryLesionDataset(Dataset):
    """Preloads JPEG bytes into RAM to remove disk I/O bottlenecks during training."""

    def __init__(self, df: pd.DataFrame, tf):
        self.df = df.reset_index(drop=True)
        self.tf = tf
        self.labels = np.array([C2I[x] for x in self.df["dx"]], dtype=np.int64)
        self.lesion_ids = self.df["lesion_id"].tolist()
        self.raw_bytes = []
        for path in self.df["path"]:
            with open(path, "rb") as f:
                self.raw_bytes.append(f.read())

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        img = Image.open(io.BytesIO(self.raw_bytes[idx])).convert("RGB")
        return self.tf(img), self.labels[idx], self.lesion_ids[idx]


def soft_cross_entropy(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    log_probs = F.log_softmax(logits, dim=-1)
    return torch.sum(-target * log_probs, dim=-1).mean()


def compute_lesion_metrics(probs: np.ndarray, labels: np.ndarray, lesion_ids: list[str]):
    """Aggregate per-image probabilities by lesion_id and compute accuracy & macro-F1."""
    eval_df = pd.DataFrame(probs, columns=CLASS_NAMES)
    eval_df["lesion_id"] = lesion_ids
    eval_df["true_target"] = labels

    grouped_probs = eval_df.groupby("lesion_id")[CLASS_NAMES].mean()
    grouped_true = eval_df.groupby("lesion_id")["true_target"].first().loc[grouped_probs.index]

    lt = grouped_true.values.astype(np.int64)
    lp = grouped_probs.values.argmax(axis=1)
    lacc = accuracy_score(lt, lp)
    _, _, lf1, _ = precision_recall_fscore_support(lt, lp, average="macro", zero_division=0)
    return lacc, lf1, lt, lp, grouped_probs


@torch.no_grad()
def predict_pytorch(model: nn.Module, loader: DataLoader, device: str, amp_dtype: torch.dtype):
    model.eval()
    probs_list, labels_list, lesion_ids = [], [], []
    use_amp = device == "cuda"
    for x, y, l_ids in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
            logits = model(x)
        probs = F.softmax(logits.float(), dim=1).cpu().numpy()
        probs_list.append(probs)
        labels_list.append(y.numpy())
        lesion_ids.extend(l_ids)
    return np.concatenate(probs_list, axis=0), np.concatenate(labels_list, axis=0), lesion_ids


class MobileExportWrapper(nn.Module):
    """Self-contained wrapper taking [B, 3, 256, 256] float32 in [0, 1] and returning probs."""

    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.backbone = backbone
        mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        x = (image - self.mean) / self.std
        logits = self.backbone(x)
        return F.softmax(logits, dim=1)


def save_single_file_onnx(onnx_path: str) -> None:
    """Ensure ONNX graph weights are embedded into one single self-contained file."""
    data_sidecar = onnx_path + ".data"
    model_proto = onnx.load(onnx_path, load_external_data=True)
    onnx.save_model(model_proto, onnx_path, save_as_external_data=False)
    if os.path.exists(data_sidecar):
        os.remove(data_sidecar)


def predict_onnx(onnx_path: str, loader: DataLoader):
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    output_name = sess.get_outputs()[0].name
    probs_list, labels_list, lesion_ids = [], [], []
    for x_raw, y, l_ids in loader:
        probs = sess.run([output_name], {input_name: x_raw.numpy()})[0]
        probs_list.append(probs)
        labels_list.append(y.numpy())
        lesion_ids.extend(l_ids)
    return np.concatenate(probs_list, axis=0), np.concatenate(labels_list, axis=0), lesion_ids


def load_splits():
    import kagglehub

    log("Downloading HAM10000 dataset via kagglehub...")
    raw_dir = kagglehub.dataset_download("kmader/skin-cancer-mnist-ham10000")
    jpg_files = glob.glob(os.path.join(raw_dir, "**", "*.jpg"), recursive=True)
    id_to_path = {os.path.splitext(os.path.basename(p))[0]: p for p in jpg_files}
    log(f"Indexed {len(id_to_path)} unique .jpg image IDs from {raw_dir}")

    train_df = pd.read_csv(os.path.join(SPLIT_DIR, "train_split.csv"))
    val_df = pd.read_csv(os.path.join(SPLIT_DIR, "val_split.csv"))
    test_df = pd.read_csv(os.path.join(SPLIT_DIR, "test_split.csv"))

    for name, df_s in [("train", train_df), ("val", val_df), ("test", test_df)]:
        df_s["path"] = df_s["image_id"].map(id_to_path)
        missing_count = int(df_s["path"].isna().sum())
        assert missing_count == 0, f"{missing_count} missing image IDs in {name} split"
        nonexistent = [p for p in df_s["path"] if not os.path.exists(p)]
        assert len(nonexistent) == 0, f"{len(nonexistent)} missing files on disk in {name} split"

    assert len(set(train_df["lesion_id"]) & set(val_df["lesion_id"])) == 0
    assert len(set(train_df["lesion_id"]) & set(test_df["lesion_id"])) == 0
    assert len(set(val_df["lesion_id"]) & set(test_df["lesion_id"])) == 0
    assert len(train_df) == 7991, f"Expected 7991 train images, got {len(train_df)}"
    assert len(val_df) == 1025, f"Expected 1025 val images, got {len(val_df)}"
    assert len(test_df) == 999, f"Expected 999 test images, got {len(test_df)}"
    assert test_df["lesion_id"].nunique() == 747, (
        f"Expected 747 unique test lesions, got {test_df['lesion_id'].nunique()}"
    )

    log(
        f"Verified lesion-disjoint splits -> Train: {len(train_df)} | "
        f"Val: {len(val_df)} ({val_df['lesion_id'].nunique()} lesions) | "
        f"Test: {len(test_df)} ({test_df['lesion_id'].nunique()} lesions)"
    )
    return train_df, val_df, test_df


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    set_seed(SEED)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp_dtype = (
        torch.bfloat16
        if (device == "cuda" and torch.cuda.is_bf16_supported())
        else torch.float16
    )
    log(f"PyTorch: {torch.__version__} | timm: {timm.__version__} | Device: {device} | AMP: {amp_dtype}")
    if device == "cuda":
        props = torch.cuda.get_device_properties(0)
        log(f"GPU: {props.name} | Total VRAM: {props.total_memory / (1024 ** 3):.2f} GB")

    train_df, val_df, test_df = load_splits()

    train_tf = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(90),
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.65, 1.0), ratio=(0.8, 1.2)),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.08),
        transforms.RandomAffine(degrees=0, shear=12),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.2)),
    ])
    val_tf = transforms.Compose([
        transforms.Resize(RESIZE_SIZE),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    raw_test_tf = transforms.Compose([
        transforms.Resize(RESIZE_SIZE),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
    ])

    t_load = time.time()
    train_ds = InMemoryLesionDataset(train_df, train_tf)
    val_ds = InMemoryLesionDataset(val_df, val_tf)
    test_ds = InMemoryLesionDataset(test_df, val_tf)
    raw_test_ds = InMemoryLesionDataset(test_df, raw_test_tf)
    log(f"Preloaded all image bytes into RAM in {time.time() - t_load:.1f}s")

    class_counts = np.bincount(train_ds.labels, minlength=NC).astype(np.float32)
    sample_weights = 1.0 / class_counts[train_ds.labels]
    sampler = WeightedRandomSampler(
        torch.from_numpy(sample_weights).double(), len(train_ds), replacement=True
    )

    num_workers = min(4, os.cpu_count() or 2)
    loader_kw = dict(
        num_workers=num_workers,
        pin_memory=(device == "cuda"),
        persistent_workers=(num_workers > 0),
    )
    train_ld = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler, drop_last=True, **loader_kw)
    val_ld = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, **loader_kw)
    test_ld = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, **loader_kw)
    raw_test_ld = DataLoader(raw_test_ds, batch_size=BATCH_SIZE, shuffle=False, **loader_kw)

    model = timm.create_model(MODEL_NAME, pretrained=True, num_classes=NC).to(device)
    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    log(f"Initialized {MODEL_NAME} ({total_params:.2f}M parameters)")

    head_params = [p for n, p in model.named_parameters() if "head" in n and p.requires_grad]
    backbone_params = [p for n, p in model.named_parameters() if "head" not in n and p.requires_grad]
    assert len(head_params) > 0 and len(backbone_params) > 0

    mixup_fn = Mixup(
        mixup_alpha=0.2,
        cutmix_alpha=1.0,
        prob=0.5,
        switch_prob=0.5,
        mode="batch",
        label_smoothing=0.1,
        num_classes=NC,
    )

    opt = optim.AdamW(
        [
            {"params": backbone_params, "lr": BACKBONE_LR},
            {"params": head_params, "lr": HEAD_LR},
        ],
        weight_decay=WEIGHT_DECAY,
    )
    sch = SequentialLR(
        opt,
        schedulers=[
            LinearLR(opt, start_factor=0.01, end_factor=1.0, total_iters=3),
            CosineAnnealingLR(opt, T_max=EPOCHS - 3, eta_min=1e-6),
        ],
        milestones=[3],
    )

    ema = ModelEmaV2(model, decay=0.995, device=device)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda" and amp_dtype == torch.float16))

    best_path = os.path.join(OUT_DIR, "convnext_femto_best.pt")
    history_path = os.path.join(OUT_DIR, "training_history.csv")

    best_f1 = -1.0
    best_epoch = 0
    stale = 0
    history = []
    num_batches = len(train_ld)

    log("\n" + "=" * 64)
    log("  TRAINING CONVNEXT-FEMTO (256x256, SOFT-CE + MIXUP + EMA)")
    log("=" * 64)

    for ep in range(1, EPOCHS + 1):
        t0 = time.time()
        model.train()
        epoch_loss = 0.0

        for x, y, _ in train_ld:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            x_m, tgt = mixup_fn(x, y)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=(device == "cuda")):
                logits = model(x_m)
            loss = soft_cross_entropy(logits.float(), tgt)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at epoch {ep}: {loss.item()}")

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            ema.update(model)

            epoch_loss += loss.item()

        sch.step()
        epoch_loss /= num_batches

        val_probs, val_labels, val_lids = predict_pytorch(ema.module, val_ld, device, amp_dtype)
        val_img_acc = accuracy_score(val_labels, val_probs.argmax(axis=1))
        val_lesion_acc, val_lesion_f1, _, _, _ = compute_lesion_metrics(
            val_probs, val_labels, val_lids
        )
        elapsed = time.time() - t0

        history.append({
            "epoch": ep,
            "train_loss": epoch_loss,
            "val_img_acc": val_img_acc,
            "val_lesion_acc": val_lesion_acc,
            "val_lesion_f1": val_lesion_f1,
            "seconds": elapsed,
        })
        pd.DataFrame(history).to_csv(history_path, index=False)

        log(
            f"  [EP {ep:02d}/{EPOCHS}] Loss: {epoch_loss:.4f} | "
            f"Val Img Acc: {val_img_acc:.4f} | Val Lesion Acc: {val_lesion_acc:.4f} | "
            f"Val Lesion F1: {val_lesion_f1:.4f} | {elapsed:.1f}s"
        )

        if val_lesion_f1 > best_f1 + MIN_DELTA:
            best_f1 = val_lesion_f1
            best_epoch = ep
            stale = 0
            torch.save(
                {
                    "model_state": ema.module.state_dict(),
                    "epoch": ep,
                    "val_lesion_acc": float(val_lesion_acc),
                    "val_lesion_f1": float(val_lesion_f1),
                    "model_name": MODEL_NAME,
                    "img_size": IMG_SIZE,
                    "class_names": CLASS_NAMES,
                },
                best_path,
            )
            log("    *BEST CONVNEXT-FEMTO SAVED*")
        else:
            stale += 1

        if stale >= PATIENCE:
            log(f"  EarlyStop triggered at epoch {ep} (best epoch: {best_epoch})")
            break

    # -----------------------------------------------------------------------
    # Final Test Evaluation (Exact On-Device 1x Single-Crop Protocol)
    # -----------------------------------------------------------------------
    log("\n" + "=" * 64)
    log("  FINAL TEST EVALUATION (1x SINGLE CROP @ 256x256)")
    log("=" * 64)

    ckpt = torch.load(best_path, map_location=device)
    eval_model = timm.create_model(MODEL_NAME, pretrained=False, num_classes=NC).to(device)
    eval_model.load_state_dict(ckpt["model_state"])
    eval_model.eval()
    log(
        f"Loaded best checkpoint from epoch {ckpt['epoch']} "
        f"(Val Lesion Acc: {ckpt['val_lesion_acc']:.4f}, Val Lesion F1: {ckpt['val_lesion_f1']:.4f})"
    )

    test_probs, test_labels, test_lids = predict_pytorch(eval_model, test_ld, device, torch.float32)
    pt_img_acc = accuracy_score(test_labels, test_probs.argmax(axis=1))
    _, _, pt_img_f1, _ = precision_recall_fscore_support(
        test_labels, test_probs.argmax(axis=1), average="macro", zero_division=0
    )
    pt_lacc, pt_lf1, lt, lp, lesion_grouped = compute_lesion_metrics(
        test_probs, test_labels, test_lids
    )
    report_txt = classification_report(lt, lp, target_names=CLASS_NAMES, zero_division=0)

    log(f"[IMAGE-LEVEL  ({len(test_labels)} images)]  Accuracy: {pt_img_acc:.4f} | Macro-F1: {pt_img_f1:.4f}")
    log(f"[LESION-LEVEL ({len(lt)} lesions)] Accuracy: {pt_lacc:.4f} | Macro-F1: {pt_lf1:.4f}\n")
    log(report_txt)

    lesion_out = lesion_grouped.copy()
    lesion_out["true_label"] = [CLASS_NAMES[int(i)] for i in lt]
    lesion_out["pred_label"] = [CLASS_NAMES[int(i)] for i in lp]
    lesion_out.to_csv(os.path.join(OUT_DIR, "lesion_predictions.csv"))

    with open(os.path.join(OUT_DIR, "lesion_metrics.txt"), "w", encoding="utf-8") as f:
        f.write(
            f"Model: {MODEL_NAME} (img_size={IMG_SIZE}, 1x single-crop)\n"
            f"Best Epoch: {ckpt['epoch']}\n"
            f"Images: {len(test_labels)} | Image Accuracy: {pt_img_acc:.4f} | Image Macro-F1: {pt_img_f1:.4f}\n"
            f"Lesions: {len(lt)} | Lesion Accuracy: {pt_lacc:.4f} | Lesion Macro-F1: {pt_lf1:.4f}\n\n"
            f"{report_txt}"
        )

    cm = confusion_matrix(lt, lp)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.title(f"ConvNeXt-Femto Mobile (Lesion Acc={pt_lacc:.4f}, Macro-F1={pt_lf1:.4f})")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    cm_path = os.path.join(OUT_DIR, "cm_mobile_femto.png")
    plt.savefig(cm_path, dpi=150)
    plt.close()

    # -----------------------------------------------------------------------
    # Self-Contained ONNX Export (FP32 + FP16) & Full Verification
    # -----------------------------------------------------------------------
    log("\n" + "=" * 64)
    log("  EXPORTING & VERIFYING MOBILE ONNX MODELS")
    log("=" * 64)

    export_wrapper = MobileExportWrapper(eval_model.cpu()).eval()
    dummy_input = torch.rand(1, 3, IMG_SIZE, IMG_SIZE, dtype=torch.float32)

    fp32_path = os.path.join(OUT_DIR, "convnext_femto_fp32.onnx")
    fp16_path = os.path.join(OUT_DIR, "convnext_femto_fp16.onnx")

    torch.onnx.export(
        export_wrapper,
        dummy_input,
        fp32_path,
        opset_version=17,
        dynamo=False,
        do_constant_folding=True,
        input_names=["image"],
        output_names=["probs"],
        dynamic_axes={"image": {0: "batch"}, "probs": {0: "batch"}},
    )
    save_single_file_onnx(fp32_path)
    onnx.checker.check_model(fp32_path)

    fp32_proto = onnx.load(fp32_path)
    fp16_proto = onnx_fp16.convert_float_to_float16(fp32_proto, keep_io_types=True)
    onnx.save_model(fp16_proto, fp16_path, save_as_external_data=False)
    save_single_file_onnx(fp16_path)

    fp32_probs, fp32_labels, fp32_lids = predict_onnx(fp32_path, raw_test_ld)
    fp32_diff = float(np.max(np.abs(fp32_probs - test_probs)))
    fp32_lacc, fp32_lf1, _, _, _ = compute_lesion_metrics(fp32_probs, fp32_labels, fp32_lids)

    fp16_probs, fp16_labels, fp16_lids = predict_onnx(fp16_path, raw_test_ld)
    fp16_diff = float(np.max(np.abs(fp16_probs - test_probs)))
    fp16_lacc, fp16_lf1, _, _, _ = compute_lesion_metrics(fp16_probs, fp16_labels, fp16_lids)

    fp32_mb = os.path.getsize(fp32_path) / (1024 * 1024)
    fp16_mb = os.path.getsize(fp16_path) / (1024 * 1024)

    log(f"ONNX FP32 ({fp32_mb:.2f} MB) -> max_abs_diff={fp32_diff:.6f} | Lesion Acc={fp32_lacc:.4f} | Macro-F1={fp32_lf1:.4f}")
    log(f"ONNX FP16 ({fp16_mb:.2f} MB) -> max_abs_diff={fp16_diff:.6f} | Lesion Acc={fp16_lacc:.4f} | Macro-F1={fp16_lf1:.4f}")

    assert fp32_diff < 1e-4, f"ONNX FP32 numerical drift too large: {fp32_diff}"
    assert fp16_diff < 1e-2, f"ONNX FP16 numerical drift too large: {fp16_diff}"

    config = {
        "model_name": MODEL_NAME,
        "recommended_file": "convnext_femto_fp16.onnx",
        "files": {
            "fp16_onnx_mb": round(fp16_mb, 2),
            "fp32_onnx_mb": round(fp32_mb, 2),
        },
        "input": {
            "name": "image",
            "dtype": "float32",
            "shape": [1, 3, IMG_SIZE, IMG_SIZE],
            "layout": "NCHW",
            "color_space": "RGB",
            "value_range": [0.0, 1.0],
            "preprocessing": "Resize short side to 288, center crop 256x256, divide uint8 pixels by 255.0 (ImageNet mean/std normalization is baked inside ONNX).",
        },
        "output": {
            "name": "probs",
            "dtype": "float32",
            "shape": [1, NC],
            "postprocessing": "Already softmax probabilities (no softmax needed in JS).",
        },
        "class_names": CLASS_NAMES,
        "class_full_names": CLASS_FULL_NAMES,
        "training": {
            "seed": SEED,
            "best_epoch": int(ckpt["epoch"]),
            "total_params_millions": round(total_params, 2),
            "val_lesion_accuracy": round(float(ckpt["val_lesion_acc"]), 4),
            "val_lesion_macro_f1": round(float(ckpt["val_lesion_f1"]), 4),
        },
        "test_metrics_747_lesions_1x_crop": {
            "pytorch_fp32": {
                "image_accuracy": round(float(pt_img_acc), 4),
                "image_macro_f1": round(float(pt_img_f1), 4),
                "lesion_accuracy": round(float(pt_lacc), 4),
                "lesion_macro_f1": round(float(pt_lf1), 4),
            },
            "onnx_fp32": {
                "lesion_accuracy": round(float(fp32_lacc), 4),
                "lesion_macro_f1": round(float(fp32_lf1), 4),
                "max_abs_diff_vs_pytorch": round(fp32_diff, 6),
            },
            "onnx_fp16": {
                "lesion_accuracy": round(float(fp16_lacc), 4),
                "lesion_macro_f1": round(float(fp16_lf1), 4),
                "max_abs_diff_vs_pytorch": round(fp16_diff, 6),
            },
        },
    }
    with open(os.path.join(OUT_DIR, "mobile_model_config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    log("\nDONE. All outputs written to " + OUT_DIR)


if __name__ == "__main__":
    main()
