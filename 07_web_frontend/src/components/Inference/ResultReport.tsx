import React, { useEffect, useState } from 'react';
import { CheckCircle2, XCircle, AlertTriangle } from 'lucide-react';
import { LESION_CLASSES } from '../../data/lesionClasses';
import type { EvaluationResult } from '../../types';

// Two classes closer than this are worth pointing out: the top answer could easily have been the other one.
const CLOSE_CALL_POINTS = 5;

const CATEGORY_STYLES = {
  Malignant: 'bg-malignant-bg text-malignant',
  Premalignant: 'bg-premalignant-bg text-premalignant',
  Benign: 'bg-benign-bg text-benign',
};

const PANEL = 'rounded-3xl border border-rule bg-paper-2 p-5 sm:p-6 md:p-7';
const PANEL_TITLE = 'm-0 font-body text-sm font-medium tracking-normal text-ink-2';

const Answer: React.FC<{ title: string; label: string; code: string }> = ({ title, label, code }) => {
  const category = LESION_CLASSES[code]?.category;
  return (
    <div className="flex items-center justify-between gap-4 rounded-2xl bg-white/10 p-4">
      <div className="min-w-0">
        <p className="m-0 text-xs text-white">{title}</p>
        <p className="m-0 mt-1 text-base font-semibold text-white">{label}</p>
      </div>
      {category && (
        <span className={`shrink-0 rounded-full px-2.5 py-1 text-xs font-medium ${CATEGORY_STYLES[category]}`}>{category}</span>
      )}
    </div>
  );
};

/** The answer to check: what the dataset says, what the model said, and whether they agree. */
const Verdict: React.FC<{ result: EvaluationResult; run: boolean }> = ({ result, run }) => {
  const [first, second] = result.probabilities;
  const isCloseCall = second && first.pct - second.pct < CLOSE_CALL_POINTS;
  const details = [
    result.latencyMs !== undefined && `${result.latencyMs.toFixed(1)} ms`,
    result.gpuMs !== undefined && `GPU pass ${result.gpuMs.toFixed(1)} ms`,
    `${result.images.length} ${result.images.length === 1 ? 'image' : 'images'}`,
  ].filter(Boolean);

  return (
    <section className="metric-feature lg:col-span-5 lg:row-span-2 rounded-3xl p-5 sm:p-7 md:p-9 flex flex-col justify-between gap-8 text-white">
      <div>
        <div className="flex items-center gap-3">
          <span className={`grid place-items-center size-11 shrink-0 rounded-full ${result.isCorrect ? 'bg-benign-bg text-benign' : 'bg-malignant-bg text-malignant'}`}>
            {result.isCorrect ? <CheckCircle2 className="size-6" /> : <XCircle className="size-6" />}
          </span>
          <div>
            <h2 className="m-0 max-w-none font-outfit text-2xl sm:text-3xl font-normal tracking-[-0.01em] text-white">
              {result.isCorrect ? 'Correct prediction' : 'Incorrect prediction'}
            </h2>
            <p className="m-0 mt-1 font-mono text-xs text-white">{result.lesionId}</p>
          </div>
        </div>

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
        <Answer title="True label (dataset)" label={result.trueLabel} code={result.trueCode} />
        <Answer title="Model prediction" label={result.predictedLabel} code={result.predictedCode} />
        {isCloseCall && (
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
  );
};

/** One image stays modest, and an odd count fills the row on anything wider than a phone. */
const imageColumns = (count: number) => {
  if (count === 1) return 'grid-cols-1 max-w-sm';
  return count % 2 === 0 ? 'grid-cols-2' : 'grid-cols-2 sm:grid-cols-3';
};

const ImagesPanel: React.FC<{ result: EvaluationResult }> = ({ result }) => (
  <section className={`lg:col-span-7 ${PANEL}`}>
    <div className="mb-4 flex flex-wrap items-baseline justify-between gap-2">
      <h3 className={PANEL_TITLE}>Prediction per image</h3>
      {result.images.length > 1 && <p className="m-0 text-xs text-ink-2">The final answer averages these {result.images.length} images.</p>}
    </div>
    <div className={`grid gap-3 ${imageColumns(result.images.length)}`}>
      {result.images.map((image, index) => {
        const matchesTruth = image.predictedCode === result.trueCode;
        return (
          <figure key={image.url} className="m-0 min-w-0 overflow-hidden rounded-2xl border border-rule bg-paper">
            <img alt={`Lesion ${result.lesionId}, image ${index + 1}`} src={image.url} className="aspect-[4/3] w-full bg-paper-3 object-cover" />
            <figcaption className="flex flex-wrap items-center justify-between gap-x-2 gap-y-0.5 px-2.5 py-2">
              {image.predictedCode && (
                <span className={`flex items-center gap-1 text-xs font-semibold num ${matchesTruth ? 'text-benign' : 'text-malignant'}`}>
                  {matchesTruth ? <CheckCircle2 className="size-3.5 shrink-0" /> : <XCircle className="size-3.5 shrink-0" />}
                  {image.predictedCode} {image.predictedPct?.toFixed(1)}%
                </span>
              )}
              <span className="font-mono text-[11px] text-ink-2">{image.imageId ?? `Image ${index + 1}`}</span>
            </figcaption>
          </figure>
        );
      })}
    </div>
  </section>
);

const ProbabilityPanel: React.FC<{ result: EvaluationResult; run: boolean }> = ({ result, run }) => (
  <section className={`lg:col-span-7 ${PANEL}`}>
    <h3 className={`${PANEL_TITLE} mb-4`}>Probability for each class</h3>
    <ul className="m-0 p-0 list-none space-y-2.5">
      {result.probabilities.map((item, index) => {
        const isTop = index === 0;
        const name = LESION_CLASSES[item.code]?.name ?? item.code;
        return (
          <li key={item.code} title={`${name}: ${item.pct.toFixed(2)}%`} className="grid grid-cols-[minmax(0,1fr)_auto] sm:grid-cols-[minmax(0,14rem)_minmax(0,1fr)_3.5rem] items-center gap-x-3 gap-y-1 text-sm">
            <span className={`flex flex-wrap items-center gap-x-2 min-w-0 ${isTop ? 'font-semibold text-ink' : 'text-ink-2'}`}>
              <span>{name}</span>
              {item.code === result.trueCode && (
                <span className="rounded-full bg-accent px-2 py-0.5 text-[11px] font-medium text-white">True</span>
              )}
            </span>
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
);

/** The full answer for one lesion, laid out like the Results section of the landing page. */
export const ResultReport: React.FC<{ result: EvaluationResult }> = ({ result }) => {
  const [run, setRun] = useState(false);

  // The bars grow in once, after the first paint.
  useEffect(() => {
    const frame = requestAnimationFrame(() => setRun(true));
    return () => cancelAnimationFrame(frame);
  }, []);

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 md:gap-5">
      <Verdict result={result} run={run} />
      <ImagesPanel result={result} />
      <ProbabilityPanel result={result} run={run} />
    </div>
  );
};
