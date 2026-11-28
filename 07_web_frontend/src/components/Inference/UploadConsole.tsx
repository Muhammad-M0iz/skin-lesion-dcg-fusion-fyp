import React, { useEffect, useRef, useState } from 'react';
import { RefreshCw, UploadCloud, X, AlertTriangle, ShieldAlert, CheckCircle2, XCircle } from 'lucide-react';
import { predictUploadedImages } from '../../api/gradioClient';
import { LESION_CLASSES } from '../../data/lesionClasses';
import type { UploadResult } from '../../types';

const MAX_FILES = 8;
const MAX_MB = 15;
const PANEL = 'rounded-3xl border border-rule bg-paper-2 p-5 sm:p-6 md:p-7';
const PANEL_TITLE = 'm-0 font-body text-sm font-medium tracking-normal text-ink-2';

const CATEGORY_STYLES = {
  Malignant: 'bg-malignant-bg text-malignant',
  Premalignant: 'bg-premalignant-bg text-premalignant',
  Benign: 'bg-benign-bg text-benign',
};

const UploadReport: React.FC<{ result: UploadResult }> = ({ result }) => {
  const [run, setRun] = useState(false);
  useEffect(() => {
    const frame = requestAnimationFrame(() => setRun(true));
    return () => cancelAnimationFrame(frame);
  }, []);

  const [first, second] = result.probabilities;
  const category = result.predictedCode ? LESION_CLASSES[result.predictedCode]?.category : undefined;
  const details = [
    result.latencyMs !== undefined && `${result.latencyMs.toFixed(1)} ms`,
    result.gpuMs !== undefined && `GPU pass ${result.gpuMs.toFixed(1)} ms`,
    `${result.images.length} ${result.images.length === 1 ? 'image' : 'images'}`,
  ].filter(Boolean);

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 md:gap-5">
      {result.rejected ? (
        <section role="alert" className="lg:col-span-5 rounded-3xl border border-warning-border bg-warning-bg p-6 sm:p-7">
          <p className="m-0 flex items-center gap-2 text-base font-semibold text-ink">
            <ShieldAlert className="size-5 text-warning" />
            Not a dermoscopic image
          </p>
          <p className="m-0 mt-3 text-sm text-ink-2">
            {result.message ?? 'Invalid input: please upload a close-up dermoscopic image of a skin lesion.'}
          </p>
          <p className="m-0 mt-3 text-xs text-ink-2">No diagnosis was made, because the image did not pass the domain check.</p>
        </section>
      ) : (
        first && (
          <section className="metric-feature lg:col-span-5 lg:row-span-2 rounded-3xl p-5 sm:p-7 md:p-9 flex flex-col justify-between gap-8 text-white">
            <div>
              <h2 className="m-0 font-outfit text-2xl sm:text-3xl font-normal tracking-[-0.01em] text-white">Model prediction</h2>
              <p className="m-0 mt-8 text-sm text-white">Confidence in {first.code}</p>
              <p className="m-0 mt-1 font-outfit text-[clamp(3.5rem,6vw,5.5rem)] leading-none tracking-[-0.02em] num">
                {first.pct.toFixed(2)}
                <span className="text-[0.5em] align-[0.55em] ml-1 text-white">%</span>
              </p>
              <div className="mt-4 h-2 rounded-full bg-white/15 overflow-hidden">
                <div style={{ width: run ? `${Math.min(100, first.pct)}%` : '0%' }} className="metric-bar h-full rounded-full bg-white" />
              </div>
            </div>
            <div className="space-y-3">
              <div className="flex items-center justify-between gap-4 rounded-2xl bg-white/10 p-4">
                <p className="m-0 text-base font-semibold text-white">{result.predictedLabel}</p>
                {category && (
                  <span className={`shrink-0 rounded-full px-2.5 py-1 text-xs font-medium ${CATEGORY_STYLES[category]}`}>{category}</span>
                )}
              </div>
              {second && first.pct - second.pct < 5 && (
                <p className="m-0 flex items-start gap-2 rounded-2xl bg-warning-bg p-4 text-sm text-ink">
                  <AlertTriangle className="mt-0.5 size-4 shrink-0 text-warning" />
                  <span>
                    Close call: {first.code} {first.pct.toFixed(2)}% and {second.code} {second.pct.toFixed(2)}%.
                  </span>
                </p>
              )}
              <p className="m-0 pt-2 font-mono text-xs text-white">{details.join(' · ')}</p>
            </div>
          </section>
        )
      )}

      <section className={`lg:col-span-7 ${PANEL}`}>
        <div className="mb-4 flex flex-wrap items-baseline justify-between gap-2">
          <h3 className={PANEL_TITLE}>Uploaded images</h3>
          {!result.rejected && result.images.filter((i) => i.accepted).length > 1 && (
            <p className="m-0 text-xs text-ink-2">The final answer averages the accepted images.</p>
          )}
        </div>
        <div className="grid grid-cols-2 sm:grid-cols-3 gap-3">
          {result.images.map((image, index) => (
            <figure key={image.previewUrl} className="m-0 min-w-0 overflow-hidden rounded-2xl border border-rule bg-paper">
              <img alt={`Uploaded image ${index + 1}`} src={image.previewUrl} className="aspect-[4/3] w-full bg-paper-3 object-cover" />
              <figcaption className="px-2.5 py-2 space-y-0.5">
                <span className={`flex items-center gap-1 text-xs font-semibold num ${image.accepted ? 'text-benign' : 'text-malignant'}`}>
                  {image.accepted ? <CheckCircle2 className="size-3.5 shrink-0" /> : <XCircle className="size-3.5 shrink-0" />}
                  {image.accepted
                    ? image.predictedCode
                      ? `${image.predictedCode} ${image.predictedPct?.toFixed(1)}%`
                      : 'Accepted'
                    : 'Rejected'}
                </span>
                <span className="block truncate font-mono text-[11px] text-ink-2" title={image.filename}>
                  {image.filename}
                </span>
                {image.skinScore !== undefined && (
                  <span className="block text-[11px] text-ink-2">Skin-lesion score {(image.skinScore * 100).toFixed(1)}%</span>
                )}
              </figcaption>
            </figure>
          ))}
        </div>
      </section>

      {!result.rejected && result.probabilities.length > 0 && (
        <section className={`lg:col-span-7 ${PANEL}`}>
          <h3 className={`${PANEL_TITLE} mb-4`}>Probability for each class</h3>
          <ul className="m-0 p-0 list-none space-y-2.5">
            {result.probabilities.map((item, index) => {
              const isTop = index === 0;
              return (
                <li key={item.code} className="grid grid-cols-[minmax(0,1fr)_auto] sm:grid-cols-[minmax(0,14rem)_minmax(0,1fr)_3.5rem] items-center gap-x-3 gap-y-1 text-sm">
                  <span className={isTop ? 'font-semibold text-ink' : 'text-ink-2'}>{LESION_CLASSES[item.code]?.name ?? item.code}</span>
                  <span className="order-last col-span-2 sm:order-none sm:col-span-1 h-2 rounded-full bg-paper-3 overflow-hidden">
                    <span
                      style={{ width: run ? `${Math.min(100, item.pct)}%` : '0%', transitionDelay: `${index * 60}ms` }}
                      className={`metric-bar block h-full rounded-full ${isTop ? 'bg-accent' : 'bg-[#7C909A]'}`}
                    />
                  </span>
                  <span className={`num text-right ${isTop ? 'font-semibold text-ink' : 'text-ink-2'}`}>{item.pct.toFixed(2)}%</span>
                </li>
              );
            })}
          </ul>
        </section>
      )}

      <p className="lg:col-span-12 m-0 text-xs text-ink-2">
        Research prototype, not a medical device or clinical diagnosis. Uploaded images are processed in memory and are not stored.
      </p>
    </div>
  );
};

export const UploadConsole: React.FC = () => {
  const [files, setFiles] = useState<File[]>([]);
  const [result, setResult] = useState<UploadResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  const addFiles = (incoming: FileList | File[]) => {
    const list = Array.from(incoming);
    const valid = list.filter((f) => /^image\/(jpeg|png)$/.test(f.type) && f.size <= MAX_MB * 1024 * 1024);
    setResult(null);
    setError(
      valid.length < list.length ? `Only JPG or PNG images up to ${MAX_MB} MB are accepted.` : null,
    );
    setFiles((prev) => [...prev, ...valid].slice(0, MAX_FILES));
  };

  const removeFile = (index: number) => {
    setFiles((prev) => prev.filter((_, i) => i !== index));
    setResult(null);
    setError(null);
  };

  const analyse = async () => {
    setBusy(true);
    setError(null);
    setResult(null);
    try {
      setResult(await predictUploadedImages(files));
    } catch (err) {
      console.error('Upload inference failed:', err);
      setError(err instanceof Error ? err.message : 'The model server could not process the upload.');
    } finally {
      setBusy(false);
    }
  };

  return (
    <>
      <section className="mb-5 rounded-3xl border border-rule bg-paper-2 p-5 md:p-6 space-y-4">
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            addFiles(e.dataTransfer.files);
          }}
          className={`rounded-2xl border-2 border-dashed px-6 py-10 text-center transition-colors ${dragging ? 'border-accent bg-paper' : 'border-rule'}`}
        >
          <UploadCloud className="mx-auto mb-3 h-8 w-8 text-secondary" />
          <p className="m-0 text-sm font-medium text-accent">Drag and drop dermoscopic images here</p>
          <p className="m-0 mt-1 text-xs text-muted">JPG or PNG, up to {MAX_FILES} images. Images of the same lesion are averaged.</p>
          <p className="m-0 mx-auto mt-3 max-w-xl text-xs text-ink-2">
            Dermoscopic (dermatoscope) images only. The model knows 7 lesion types (MEL, NV, BCC, AKIEC, BKL, DF, VASC);
            ordinary phone photos and other conditions such as acne or rashes are rejected or cannot be recognised.
          </p>
          <button
            type="button"
            onClick={() => inputRef.current?.click()}
            disabled={busy}
            className="mt-4 rounded-lg border border-rule bg-paper px-4 py-2 text-sm font-medium text-accent hover:bg-paper-2 transition-colors cursor-pointer disabled:opacity-50 focus-visible:outline-2 focus-visible:outline-accent"
          >
            Choose files
          </button>
          <input
            ref={inputRef}
            type="file"
            accept="image/jpeg,image/png"
            multiple
            hidden
            onChange={(e) => {
              if (e.target.files) addFiles(e.target.files);
              e.target.value = '';
            }}
          />
        </div>

        {files.length > 0 && (
          <ul className="m-0 p-0 list-none flex flex-wrap gap-2">
            {files.map((file, i) => (
              <li key={`${file.name}-${i}`} className="flex items-center gap-2 rounded-full border border-rule bg-paper px-3 py-1 text-xs font-mono text-ink-2">
                <span className="max-w-[12rem] truncate">{file.name}</span>
                <button type="button" aria-label={`Remove ${file.name}`} onClick={() => removeFile(i)} disabled={busy} className="cursor-pointer text-muted hover:text-ink">
                  <X className="size-3.5" />
                </button>
              </li>
            ))}
          </ul>
        )}

        <button
          onClick={analyse}
          disabled={busy || files.length === 0}
          className="w-full md:w-56 py-3 px-6 bg-accent text-white text-sm font-medium rounded-xl hover:bg-primary-container transition-colors flex justify-center items-center gap-2 disabled:opacity-50 cursor-pointer whitespace-nowrap focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent"
        >
          {busy ? (
            <>
              <RefreshCw className="w-4 h-4 motion-safe:animate-spin motion-reduce:animate-none" />
              <span>Analysing…</span>
            </>
          ) : (
            <span>Analyse {files.length > 1 ? 'images' : 'image'}</span>
          )}
        </button>
      </section>

      {error && (
        <div role="alert" className="mb-5 rounded-3xl border border-warning-border bg-warning-bg p-5">
          <p className="m-0 flex items-center gap-2 text-sm font-semibold text-ink">
            <AlertTriangle className="h-4 w-4 text-warning" />
            {error}
          </p>
        </div>
      )}

      {result && <UploadReport result={result} />}
    </>
  );
};
