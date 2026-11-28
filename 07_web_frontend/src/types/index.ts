export interface LesionImage {
  url: string;
  /** ISIC image ID, so the image can be looked up in the dataset. */
  imageId?: string;
  /** The model's prediction for this image alone, before images are averaged per lesion. */
  predictedCode?: string;
  predictedPct?: number;
}

export interface ClassProbability {
  code: string;
  pct: number;
}

export interface EvaluationResult {
  lesionId: string;
  isCorrect: boolean;
  trueLabel: string;
  trueCode: string;
  predictedLabel: string;
  predictedCode: string;
  images: LesionImage[];
  /** Every class, highest first. */
  probabilities: ClassProbability[];
  latencyMs?: number;
  gpuMs?: number;
}

export interface GroupedLesionsResponse {
  [className: string]: string[];
}

export interface UploadedImageResult {
  /** Local browser preview of the file the user chose. */
  previewUrl: string;
  filename: string;
  /** CLIP domain-gate score: probability the image is a skin lesion. */
  skinScore?: number;
  accepted: boolean;
  predictedCode?: string;
  predictedPct?: number;
}

export interface UploadResult {
  /** True when the CLIP gate refused every image, so no diagnosis was made. */
  rejected: boolean;
  message?: string;
  predictedLabel?: string;
  predictedCode?: string;
  probabilities: ClassProbability[];
  images: UploadedImageResult[];
  latencyMs?: number;
  gpuMs?: number;
}

export interface LesionPreview {
  dx: string;
  label: string;
  images: { image_id: string; thumb: string }[];
}

export type LesionPreviewMap = Record<string, LesionPreview>;
