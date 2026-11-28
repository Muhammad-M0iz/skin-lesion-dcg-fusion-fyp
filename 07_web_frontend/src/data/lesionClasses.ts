export type LesionCategory = 'Malignant' | 'Premalignant' | 'Benign';

export const LESION_CLASSES: Record<string, { name: string; category: LesionCategory }> = {
  MEL: { name: 'Melanoma', category: 'Malignant' },
  BCC: { name: 'Basal Cell Carcinoma', category: 'Malignant' },
  AKIEC: { name: 'Actinic Keratosis', category: 'Premalignant' },
  BKL: { name: 'Benign Keratosis', category: 'Benign' },
  NV: { name: 'Melanocytic Nevus', category: 'Benign' },
  DF: { name: 'Dermatofibroma', category: 'Benign' },
  VASC: { name: 'Vascular Lesion', category: 'Benign' },
};
