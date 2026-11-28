export function downloadThesis() {
  const link = document.createElement('a');
  link.href = '/Copy of Final-Thesis 2.0.md';
  link.download = 'Bahria-University-BSIT-S26-001-Final-Thesis-2.0.md';
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
}
