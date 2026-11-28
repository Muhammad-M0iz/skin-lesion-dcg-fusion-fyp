# ConvNeXt-Femto Mobile Model (Offline React Native)

Lightweight **4.84M-parameter** (`9.30 MB` FP16 ONNX) skin lesion classifier trained on the exact lesion-grouped HAM10000 split (`v45_results/`) using the same Chapter 3 pipeline as your FYP, with ImageNet normalization and softmax baked directly into the `.onnx` graph.

---

## 1. Verified Test Results (747 Held-Out Lesions / 999 Images)

| Model | File Size | Input / TTA | Lesion Accuracy | Lesion Macro-F1 |
|---|---|---|---|---|
| **ConvNeXt-Femto (`convnext_femto_fp16.onnx`)** | **9.30 MB** | **256×256, 1× single crop** | **90.23%** | **0.8060** |
| ConvNeXt-Femto (`convnext_femto_fp32.onnx`) | 18.50 MB | 256×256, 1× single crop | 90.23% | 0.8060 |
| Standalone MobileNetV2 (repo baseline) | 8.76 MB | 40× TTA | 88.76% | 0.7644 |
| V45 Heavy DCG (Colab run, `v45_results/`) | 275.4 MB | 448×448, 40× TTA | 92.77% *(93.44% in FYP doc)* | 0.8401 *(0.8447 in FYP doc)* |

- **ONNX Numerical Verification (`onnxruntime` CPU vs PyTorch CPU across all 999 test images):**
  - `convnext_femto_fp32.onnx`: max abs probability diff = `4e-6` (`90.23%` / `0.8060`)
  - `convnext_femto_fp16.onnx`: max abs probability diff = `0.007607` (`90.23%` / `0.8060`) — **zero accuracy or Macro-F1 loss** at half the file size.
- **Image-level test score (999 images, 1× crop):** `87.29%` Accuracy | `0.7680` Macro-F1.

---

## 2. React Native (`onnxruntime-react-native`) Inference Snippet

Use **`convnext_femto_fp16.onnx`** (bundle it as a local asset so it works 100% offline).
The graph already applies ImageNet mean/std normalization and `softmax`, so JS only passes `[1, 3, 256, 256]` RGB floats in `[0.0, 1.0]`.

```ts
import { InferenceSession, Tensor } from 'onnxruntime-react-native';

export const CLASS_NAMES = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc'] as const;

let session: InferenceSession | null = null;

export async function loadModel(modelUri: string) {
  if (!session) {
    session = await InferenceSession.create(modelUri);
  }
  return session;
}

/**
 * Convert an already resized/center-cropped 256x256 RGBA pixel buffer (Uint8Array of length 256*256*4)
 * into NCHW Float32Array [1, 3, 256, 256] scaled to [0, 1].
 * Preprocess images as: resize shorter side to 288, center-crop 256x256.
 */
export function rgbaToNchwFloat32(rgba: Uint8Array, size = 256): Float32Array {
  const area = size * size;
  const nchw = new Float32Array(3 * area);
  for (let i = 0; i < area; i++) {
    const base = i * 4;
    nchw[i] = rgba[base] / 255.0;             // R
    nchw[area + i] = rgba[base + 1] / 255.0;  // G
    nchw[2 * area + i] = rgba[base + 2] / 255.0; // B
  }
  return nchw;
}

/** Run inference on one photo -> returns 7 class probabilities summing to 1.0 */
export async function predictImage(modelUri: string, rgba256: Uint8Array): Promise<number[]> {
  const ortSession = await loadModel(modelUri);
  const inputData = rgbaToNchwFloat32(rgba256, 256);
  const inputTensor = new Tensor('float32', inputData, [1, 3, 256, 256]);
  const outputs = await ortSession.run({ image: inputTensor });
  return Array.from(outputs.probs.data as Float32Array);
}

/** Average probabilities across all photos of the same lesion_id, then pick top class */
export async function predictLesion(modelUri: string, lesionRgbaList: Uint8Array[]) {
  const avg = new Array(CLASS_NAMES.length).fill(0);
  for (const rgba of lesionRgbaList) {
    const probs = await predictImage(modelUri, rgba);
    probs.forEach((p, idx) => (avg[idx] += p / lesionRgbaList.length));
  }
  let bestIdx = 0;
  for (let i = 1; i < avg.length; i++) {
    if (avg[i] > avg[bestIdx]) bestIdx = i;
  }
  return {
    predictedClass: CLASS_NAMES[bestIdx],
    confidence: avg[bestIdx],
    probabilities: Object.fromEntries(CLASS_NAMES.map((c, i) => [c, avg[i]])),
  };
}
```

---

## 3. FYP Defense Summary (3 Points, Zero New Concepts)

- **Same leakage-free evaluation and training recipe:** `convnext_femto` (4.84M parameters, from the same ConvNeXt family used in our main fusion model) was trained on the exact same lesion-grouped HAM10000 split (`7,991` train / `1,025` val / `999` test across `747` unseen lesions) with inverse-frequency weighted sampling, Mixup/CutMix, AdamW, and EMA.
- **Built for on-device mobile limits:** While our dual-branch V45 model (`275.4 MB`, `448×448`, `40× TTA`) maximizes desktop/cloud accuracy (`92.77–93.44%`), running two backbones and 40 crops on a phone is too heavy; exporting `convnext_femto` at `256×256` in FP16 ONNX shrinks the model by **~30×** to **`9.30 MB`** with single-crop inference.
- **Strong accuracy/size trade-off:** Using a single center crop per image with lesion-level probability averaging, the offline mobile model achieves **`90.23%` lesion accuracy** and **`0.8060` Macro-F1** — outperforming the MobileNetV2 baseline (`88.76%` / `0.7644` even with 40× TTA) while keeping the model small enough to bundle inside React Native.
