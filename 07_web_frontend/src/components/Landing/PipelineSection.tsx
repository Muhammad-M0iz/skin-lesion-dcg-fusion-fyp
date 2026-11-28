import React from 'react';

const LESION_TYPES = ['MEL', 'BCC', 'AKIEC', 'DF', 'NV', 'BKL', 'VASC'];

// Each stream keeps one colour from the split to the merge, so its path can be followed by eye.
const CNN_COLOR = '#F4B58E';
const VIT_COLOR = '#8FE0F0';
const LINE_COLOR = '#FFFFFF';

const STREAMS = [
  { name: 'CNN', detail: 'ConvNeXt-Small · fine local detail', color: CNN_COLOR, tint: `${CNN_COLOR}2E` },
  { name: 'Vision Transformer', detail: 'ViT-S/16 · overall pattern', color: VIT_COLOR, tint: `${VIT_COLOR}2E` },
];

const CARD = 'rounded-2xl border border-white/15 bg-white/[0.07] p-5';
const TITLE = 'm-0 font-body text-lg font-semibold tracking-normal text-white leading-snug';
const NOTE = 'm-0 mt-2 text-sm text-white/90 leading-relaxed';

const Badge: React.FC<{ number: number; color?: string; dark?: boolean }> = ({ number, color = LINE_COLOR, dark }) => (
  <span
    style={{ backgroundColor: dark ? undefined : color }}
    className={`grid place-items-center size-7 shrink-0 rounded-full font-outfit text-sm font-medium ${dark ? 'bg-accent text-white' : 'text-ink'}`}
  >
    {number}
  </span>
);

interface ConnectorLine {
  d: string;
  color: string;
}

/** Joins two steps: lines with arrowheads on wide screens, a down arrow once the steps stack. */
const Connector: React.FC<{ lines: ConnectorLine[]; arrows: { top: string; color: string }[] }> = ({ lines, arrows }) => (
  <div aria-hidden="true" className="relative flex xl:block justify-center text-white">
    <span className="material-symbols-outlined xl:hidden!">arrow_downward</span>
    <svg viewBox="0 0 100 100" preserveAspectRatio="none" className="hidden xl:block w-full h-full overflow-visible">
      {lines.map((line) => (
        <path key={line.d} d={line.d} fill="none" stroke={line.color} strokeWidth="2.5" vectorEffect="non-scaling-stroke" />
      ))}
      {lines.map((line) => (
        <path key={line.d} d={line.d} fill="none" stroke="#FFFFFF" strokeWidth="2.5" strokeLinecap="round" vectorEffect="non-scaling-stroke" className="pipeline-flow" />
      ))}
    </svg>
    {arrows.map((arrow) => (
      <svg key={arrow.top} viewBox="0 0 10 12" style={{ top: arrow.top, color: arrow.color }} className="hidden xl:block absolute right-0 w-2.5 h-3 -translate-y-1/2">
        <path d="M0 0 L10 6 L0 12 Z" fill="currentColor" />
      </svg>
    ))}
  </div>
);

/** How one image moves through the model: it splits into two streams, merges at the gate, and becomes 7 scores. */
export const PipelineSection: React.FC = () => (
  <section id="pipeline-section" className="full-bleed [--band:var(--color-surface-low)] w-full px-6 md:px-16 py-24 bg-surface-low border-t border-rule font-body">
    <h2 className="text-4xl md:text-5xl text-ink font-normal mb-12">Diagnostic Pipeline Workflow</h2>

    <div className="metric-feature rounded-3xl p-5 md:p-8 text-white grid gap-3 xl:gap-0 xl:grid-cols-[1fr_64px_1.1fr_64px_1.05fr_64px_1fr]">
      <article className={`${CARD} flex flex-col justify-center md:max-xl:grid md:max-xl:grid-cols-[1fr_16rem] md:max-xl:gap-x-5 md:max-xl:content-center`}>
        <div className="flex items-center gap-2.5 md:max-xl:self-end">
          <Badge number={1} />
          <h3 className={TITLE}>Dermoscopic image</h3>
        </div>
        <div className="relative mt-4 overflow-hidden rounded-xl aspect-[16/9] xl:aspect-[4/3] md:max-xl:aspect-[4/3] md:max-xl:mt-0 md:max-xl:col-start-2 md:max-xl:row-start-1 md:max-xl:row-span-2">
          <img
            src="/images/dataset/ham10000-mel.jpg"
            width={600}
            height={450}
            loading="lazy"
            alt="Dermoscopic image of a melanoma from the HAM10000 dataset"
            className="w-full h-full object-cover"
          />
        </div>
        <p className={`${NOTE} md:max-xl:self-start`}>Resized to 448×448</p>
      </article>

      <Connector
        lines={[
          { d: 'M0 50 C50 50 50 25 100 25', color: CNN_COLOR },
          { d: 'M0 50 C50 50 50 75 100 75', color: VIT_COLOR },
        ]}
        arrows={[
          { top: '25%', color: CNN_COLOR },
          { top: '75%', color: VIT_COLOR },
        ]}
      />

      <div className="flex flex-col md:max-xl:flex-row gap-3">
        {STREAMS.map((stream) => (
          <article
            key={stream.name}
            style={{ borderLeftColor: stream.color, backgroundColor: stream.tint }}
            className={`${CARD} border-l-4 flex-1 flex flex-col justify-center`}
          >
            <div className="flex items-center gap-2.5">
              <Badge number={2} color={stream.color} />
              <h3 className={TITLE}>{stream.name}</h3>
            </div>
            <p className={NOTE}>{stream.detail}</p>
          </article>
        ))}
      </div>

      <Connector
        lines={[
          { d: 'M0 25 C50 25 50 50 100 50', color: CNN_COLOR },
          { d: 'M0 75 C50 75 50 50 100 50', color: VIT_COLOR },
        ]}
        arrows={[{ top: '50%', color: LINE_COLOR }]}
      />

      <article className="relative overflow-hidden rounded-2xl bg-white text-ink p-6 flex flex-col justify-center">
        <span
          aria-hidden="true"
          style={{ background: `linear-gradient(90deg, ${CNN_COLOR}, ${VIT_COLOR})` }}
          className="absolute inset-x-0 top-0 h-2"
        />
        <Badge number={3} dark />
        <h3 className="m-0 mt-4 font-body text-2xl font-semibold tracking-[-0.01em] leading-tight text-ink">Dynamic Channel Gating</h3>
        <p className="m-0 mt-3 text-sm text-ink-2 leading-relaxed">Weighs both models for each image</p>
      </article>

      <Connector lines={[{ d: 'M0 50 L100 50', color: LINE_COLOR }]} arrows={[{ top: '50%', color: LINE_COLOR }]} />

      <article className={`${CARD} flex flex-col justify-center`}>
        <div className="flex items-center gap-2.5">
          <Badge number={4} />
          <h3 className={TITLE}>7 lesion scores</h3>
        </div>
        <ul className="m-0 mt-4 p-0 list-none grid grid-cols-4 xl:grid-cols-2 gap-2">
          {LESION_TYPES.map((type) => (
            <li key={type} className="rounded-lg bg-white/10 py-2 text-center font-mono text-xs text-white last:xl:col-span-2">
              {type}
            </li>
          ))}
        </ul>
      </article>
    </div>

    <p className="m-0 mt-4 text-center text-xs text-ink-2">Image: HAM10000 via the ISIC Archive, MILK study team, CC BY-NC.</p>
  </section>
);
