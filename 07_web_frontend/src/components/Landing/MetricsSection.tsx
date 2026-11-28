import React, { useEffect, useRef, useState } from 'react';
import { LESION_ACCURACY_PCT, MACRO_F1_PCT } from '../../data/modelScores';

// Lesion-level scores from the thesis (Tables 4.3, 4.4, 5.4 and 5.5), all on the same test set.
const ACCURACY = [
  { model: 'DermAI', value: LESION_ACCURACY_PCT, highlight: true },
  { model: 'ViT-S/16 alone', value: 91.43 },
  { model: 'ConvNeXt-Small alone', value: 88.09 },
];

const MACRO_F1_ROWS = [
  { model: 'DermAI', value: MACRO_F1_PCT, highlight: true },
  { model: 'ConvNeXt-Small alone', value: 80.33 },
  { model: 'ViT-S/16 alone', value: 78.32 },
];

const BALANCE = [
  { label: 'Precision', value: 91, note: 'of its positive calls are correct' },
  { label: 'Recall', value: 81, note: 'of true cases are found' },
];

const MELANOMA_F1 = 0.74;
const RING_RADIUS = 52;
const RING_LENGTH = 2 * Math.PI * RING_RADIUS;

/** Reports once an element has scrolled into view. Reduced motion counts as already seen. */
function useSeen<T extends HTMLElement>() {
  const ref = useRef<T>(null);
  const [seen, setSeen] = useState(false);

  useEffect(() => {
    const element = ref.current;
    if (!element) return;
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      setSeen(true);
      return;
    }
    const observer = new IntersectionObserver(
      ([entry]) => {
        if (entry.isIntersecting) {
          setSeen(true);
          observer.disconnect();
        }
      },
      { threshold: 0.2 },
    );
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  return [ref, seen] as const;
}

const CountUp: React.FC<{ to: number; decimals: number; run: boolean }> = ({ to, decimals, run }) => {
  const [value, setValue] = useState(0);

  useEffect(() => {
    if (!run) return;
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      setValue(to);
      return;
    }
    let frame = 0;
    const started = performance.now();
    const tick = (now: number) => {
      const progress = Math.min((now - started) / 1600, 1);
      setValue((1 - Math.pow(1 - progress, 4)) * to);
      if (progress < 1) frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [run, to]);

  return <>{value.toFixed(decimals)}</>;
};

const CompareBars: React.FC<{
  rows: { model: string; value: number; highlight?: boolean }[];
  run: boolean;
  dark?: boolean;
}> = ({ rows, run, dark }) => (
  <ul className="m-0 p-0 list-none space-y-3.5">
    {rows.map((row, index) => (
      <li key={row.model} title={`${row.model}: ${row.value.toFixed(2)}%`}>
        <div className={`flex justify-between gap-3 text-sm mb-1.5 ${dark ? 'text-white/80' : 'text-ink-2'}`}>
          <span className={row.highlight ? `font-semibold ${dark ? 'text-white' : 'text-ink'}` : ''}>{row.model}</span>
          <span className={`num ${row.highlight ? `font-semibold ${dark ? 'text-white' : 'text-ink'}` : ''}`}>{row.value.toFixed(2)}%</span>
        </div>
        <div className={`h-2 rounded-full overflow-hidden ${dark ? 'bg-white/12' : 'bg-paper-3'}`}>
          <div
            style={{ width: run ? `${row.value}%` : '0%', transitionDelay: `${index * 120}ms` }}
            className={`metric-bar h-full rounded-full ${
              row.highlight ? (dark ? 'bg-white' : 'bg-accent') : dark ? 'bg-white/45' : 'bg-[#7C909A]'
            }`}
          />
        </div>
      </li>
    ))}
  </ul>
);

/** Results section: how the final model scored, and how far it beats each model on its own. */
export const MetricsSection: React.FC = () => {
  const [gridRef, run] = useSeen<HTMLDivElement>();

  return (
    <section id="metrics-section" className="w-full px-6 md:px-16 py-24 border-t border-rule/60 relative font-body">
      <div className="grid md:grid-cols-2 gap-6 md:gap-16 items-end mb-12">
        <h2 className="text-4xl md:text-5xl text-ink font-normal">Model Performance</h2>
        <p className="m-0 text-base text-ink-2 leading-relaxed max-w-xl">
          Tested on 747 lesions (999 images) kept separate from training. Every image of a lesion stays in one split, so the model is never tested on a lesion it has already seen.
        </p>
      </div>

      <div ref={gridRef} className="grid grid-cols-1 lg:grid-cols-12 gap-4 md:gap-5">
        <article className="metric-feature lg:col-span-5 lg:row-span-2 rounded-3xl p-7 md:p-9 flex flex-col justify-between gap-12 text-white overflow-hidden">
          <div>
            <h3 className="m-0 font-body text-sm font-medium tracking-normal text-white/80">Lesion accuracy</h3>
            <p className="font-outfit m-0 mt-4 text-[clamp(4rem,8vw,6.5rem)] leading-none tracking-[-0.02em] num">
              <CountUp to={LESION_ACCURACY_PCT} decimals={2} run={run} />
              <span className="text-[0.5em] align-[0.55em] ml-1 text-white/70">%</span>
            </p>
            <p className="m-0 mt-4 text-base text-white/80 leading-relaxed max-w-sm">
              Lesions classified correctly by DermAI, the highest score of every model in the study.
            </p>
          </div>
          <CompareBars rows={ACCURACY} run={run} dark />
        </article>

        <article className="lg:col-span-7 rounded-3xl bg-paper-2 border border-rule p-7 md:p-9 grid sm:grid-cols-[minmax(0,5fr)_minmax(0,6fr)] gap-8 items-center">
          <div>
            <h3 className="m-0 font-body text-sm font-medium tracking-normal text-ink-2">Macro-F1</h3>
            <p className="font-outfit m-0 mt-3 text-6xl leading-none tracking-[-0.02em] text-ink num">
              <CountUp to={MACRO_F1_PCT} decimals={2} run={run} />
              <span className="text-[0.5em] align-[0.55em] ml-1 text-ink-2">%</span>
            </p>
            <p className="m-0 mt-3 text-sm text-ink-2 leading-relaxed">
              Treats all 7 types equally, so rare types count as much as common moles.
            </p>
          </div>
          <CompareBars rows={MACRO_F1_ROWS} run={run} />
        </article>

        <article className="lg:col-span-4 rounded-3xl bg-malignant-bg border border-malignant/15 p-7 flex items-center gap-5">
          <svg viewBox="0 0 120 120" className="size-24 shrink-0 -rotate-90" role="img" aria-label={`Melanoma F1 score ${MELANOMA_F1}`}>
            <circle cx="60" cy="60" r={RING_RADIUS} fill="none" stroke="currentColor" strokeWidth="9" className="text-malignant/15" />
            <circle
              cx="60"
              cy="60"
              r={RING_RADIUS}
              fill="none"
              stroke="currentColor"
              strokeWidth="9"
              strokeLinecap="round"
              strokeDasharray={RING_LENGTH}
              strokeDashoffset={run ? RING_LENGTH * (1 - MELANOMA_F1) : RING_LENGTH}
              className="metric-ring text-malignant"
            />
            <text x="60" y="60" transform="rotate(90 60 60)" textAnchor="middle" dominantBaseline="central" className="font-outfit fill-ink text-[28px]">
              {MELANOMA_F1.toFixed(2)}
            </text>
          </svg>
          <div>
            <h3 className="m-0 font-body text-sm font-medium tracking-normal text-ink">Melanoma F1</h3>
            <p className="m-0 mt-1.5 text-sm text-ink-2 leading-relaxed">
              Best of all fusion models tested. Melanoma precision is 0.81.
            </p>
          </div>
        </article>

        <article className="lg:col-span-3 rounded-3xl bg-paper-2 border border-rule p-7 flex flex-col justify-center gap-5">
          {BALANCE.map((item) => (
            <div key={item.label} title={`${item.label} ${item.value}%: ${item.note}`}>
              <div className="flex items-baseline justify-between gap-3">
                <h3 className="m-0 font-body text-sm font-medium tracking-normal text-ink-2">{item.label}</h3>
                <span className="font-outfit text-2xl text-ink num">{item.value}%</span>
              </div>
              <div className="h-2 rounded-full bg-paper-3 overflow-hidden mt-2">
                <div style={{ width: run ? `${item.value}%` : '0%' }} className="metric-bar h-full rounded-full bg-accent" />
              </div>
            </div>
          ))}
        </article>
      </div>

      <p className="m-0 mt-5 text-xs text-ink-2">
        All scores are lesion-level, from the same test set. Precision and recall are macro averages across the 7 types.
      </p>
    </section>
  );
};
