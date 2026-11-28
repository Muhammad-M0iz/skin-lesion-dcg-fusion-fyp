import { Client, handle_file } from "@gradio/client";
import type { ClassProbability, EvaluationResult, GroupedLesionsResponse, LesionImage, LesionPreviewMap, UploadResult } from "../types";

const SPACE_ID = "moiz300/gated-fusion";

interface GalleryItem {
  image?: { url?: string };
  caption?: string | null;
}

interface EvaluationDetails {
  is_correct?: boolean;
  true_pathology?: string;
  predicted_pathology?: string;
  instances?: { image_id?: string }[];
}

// Gradio's outputs, in order: gallery, summary, true label, probabilities, metrics, latency, details.
type EvaluationOutputs = [
  GalleryItem[] | undefined,
  unknown,
  unknown,
  { confidences?: { label: string; confidence: number }[] } | undefined,
  unknown,
  unknown,
  EvaluationDetails | undefined,
];

let clientPromise: Promise<Client> | null = null;

function getClient(): Promise<Client> {
  if (!clientPromise) {
    const token = (typeof import.meta !== "undefined" && import.meta.env ? import.meta.env.VITE_HF_TOKEN : undefined)?.trim();
    clientPromise = Client.connect(SPACE_ID, token ? { hf_token: token } : {}).catch((error) => {
      // A failed connection must not be remembered, so that Try again really reconnects.
      clientPromise = null;
      throw error;
    });
  }
  return clientPromise;
}

/** "Melanoma (MEL)" -> "MEL" */
function codeOf(label: string): string {
  return label.match(/\(([^)]+)\)\s*$/)?.[1].toUpperCase() ?? "";
}

/** "Perspective View 1\nPred: BKL (65.4%)" -> { predictedCode: "BKL", predictedPct: 65.4 } */
function parseCaption(caption: unknown): Pick<LesionImage, "predictedCode" | "predictedPct"> {
  const match = String(caption ?? "").match(/Pred:\s*([A-Za-z]+)\s*\(([\d.]+)%\)/);
  return match ? { predictedCode: match[1].toUpperCase(), predictedPct: Number(match[2]) } : {};
}

/** "2242.3 ms (GPU Pass: 2221.2 ms)" -> { latencyMs: 2242.3, gpuMs: 2221.2 } */
function parseLatency(text: unknown): Pick<EvaluationResult, "latencyMs" | "gpuMs"> {
  const [latency, gpu] = [...String(text ?? "").matchAll(/([\d.]+)\s*ms/g)].map((m) => Number(m[1]));
  return { latencyMs: latency, gpuMs: gpu };
}

export async function fetchGroupedLesions(): Promise<GroupedLesionsResponse> {
  const client = await getClient();
  const result = await client.predict("/get_grouped_lesions", {});
  const catalog = (result.data as unknown[])?.[0] as GroupedLesionsResponse | undefined;
  if (!catalog || Object.keys(catalog).length === 0) {
    throw new Error("The model server returned no test lesions.");
  }
  return catalog;
}

/** Runs the real model. Throws rather than ever returning an answer the model did not give. */
export async function evaluateTestLesion(lesionId: string): Promise<EvaluationResult> {
  const client = await getClient();
  const result = await client.predict("/evaluate_test_lesion", { selected_lesion_id: lesionId });
  const [gallery, , , rawProbabilities, , latency, details] = result.data as EvaluationOutputs;

  const probabilities: ClassProbability[] = (rawProbabilities?.confidences ?? [])
    .map((c) => ({ code: String(c.label).toUpperCase(), pct: Number(c.confidence) * 100 }))
    .sort((a, b) => b.pct - a.pct);

  if (typeof details?.is_correct !== "boolean" || !details.true_pathology || !details.predicted_pathology || probabilities.length === 0) {
    throw new Error("The model server sent an incomplete answer.");
  }

  const images: LesionImage[] = (gallery ?? []).flatMap((item, index) => {
    const url = item.image?.url;
    return url ? [{ url, imageId: details.instances?.[index]?.image_id, ...parseCaption(item.caption) }] : [];
  });

  return {
    lesionId,
    isCorrect: details.is_correct,
    trueLabel: details.true_pathology,
    trueCode: codeOf(details.true_pathology),
    predictedLabel: details.predicted_pathology,
    predictedCode: codeOf(details.predicted_pathology),
    images,
    probabilities,
    ...parseLatency(latency),
  };
}

// Shape returned by the Space's /predict_uploaded_images endpoint (see UPLOAD_API.md).
interface UploadResponse {
  rejected?: boolean;
  message?: string;
  predicted_pathology?: string;
  probabilities?: Record<string, number> | { label: string; confidence: number }[];
  images?: {
    filename?: string;
    skin_score?: number;
    accepted?: boolean;
    predicted_pathology?: string;
    confidence?: number;
  }[];
  latency_ms?: number;
  gpu_ms?: number;
}

/**
 * Sends user-chosen images to the model. The server first runs a CLIP domain gate and
 * refuses anything that is not a skin lesion; rejected images are never diagnosed.
 */
export async function predictUploadedImages(files: File[]): Promise<UploadResult> {
  const client = await getClient();
  let data: unknown;
  try {
    const result = await client.predict("/predict_uploaded_images", [files.map((f) => handle_file(f))]);
    data = (result.data as unknown[])?.[0];
  } catch (error) {
    const e = error as { message?: string; title?: string };
    const detail = [e?.title, e?.message].filter(Boolean).join(": ") || (typeof error === "string" ? error : JSON.stringify(error));
    console.error("predict_uploaded_images failed:", error);
    throw new Error(
      detail.includes("/predict_uploaded_images")
        ? "The model server does not offer image upload yet."
        : `The model server could not process the upload (${detail.slice(0, 200)}).`,
    );
  }
  const res = (typeof data === "string" ? JSON.parse(data) : data) as UploadResponse | undefined;
  if (!res || typeof res !== "object") throw new Error("The model server sent an incomplete answer.");

  const raw = res.probabilities ?? [];
  const probabilities: ClassProbability[] = (
    Array.isArray(raw)
      ? raw.map((c) => ({ code: String(c.label).toUpperCase(), pct: Number(c.confidence) * 100 }))
      : Object.entries(raw).map(([code, p]) => ({ code: code.toUpperCase(), pct: Number(p) * 100 }))
  ).sort((a, b) => b.pct - a.pct);

  const images = files.map((file, i) => {
    const info = res.images?.[i];
    const accepted = info?.accepted !== false && !res.rejected;
    return {
      previewUrl: URL.createObjectURL(file),
      filename: info?.filename ?? file.name,
      skinScore: info?.skin_score,
      accepted,
      predictedCode: info?.predicted_pathology ? codeOf(info.predicted_pathology) || undefined : undefined,
      predictedPct: info?.confidence !== undefined ? Number(info.confidence) * 100 : undefined,
    };
  });

  if (!res.rejected && (probabilities.length === 0 || !res.predicted_pathology)) {
    throw new Error("The model server sent an incomplete answer.");
  }

  return {
    rejected: Boolean(res.rejected),
    message: res.message,
    predictedLabel: res.predicted_pathology,
    predictedCode: res.predicted_pathology ? codeOf(res.predicted_pathology) : undefined,
    probabilities,
    images,
    latencyMs: res.latency_ms,
    gpuMs: res.gpu_ms,
  };
}

/** Small JPEG previews for the lesion browser. Max 48 lesions per call. */
export async function fetchLesionThumbnails(ids: string[], size = 160): Promise<LesionPreviewMap> {
  if (ids.length === 0) return {};
  const client = await getClient();
  const result = await client.predict("/get_lesion_thumbnails", [ids.slice(0, 48).join(","), size]);
  const data = (result.data as unknown[])?.[0];
  const map = (typeof data === "string" ? JSON.parse(data) : data) as LesionPreviewMap | undefined;
  if (!map || typeof map !== "object") throw new Error("The model server sent no previews.");
  return map;
}
