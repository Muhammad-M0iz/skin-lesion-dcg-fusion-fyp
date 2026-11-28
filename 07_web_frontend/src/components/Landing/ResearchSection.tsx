import React from 'react';

interface ResearchSectionProps {
  onDownloadThesis: () => void;
  onOpenConsole: () => void;
}

const ResourceLink: React.FC<{ title: string; note: string; icon: string; onClick: () => void }> = ({ title, note, icon, onClick }) => (
  <button
    onClick={onClick}
    className="w-full flex items-center justify-between gap-4 p-4 border border-rule hover:bg-surface-low transition-colors group text-left rounded-lg cursor-pointer focus-visible:outline-2 focus-visible:outline-accent"
  >
    <div>
      <p className="text-sm text-accent font-medium mb-0.5">{title}</p>
      <p className="text-xs text-muted">{note}</p>
    </div>
    <span className="material-symbols-outlined text-muted group-hover:text-accent transition-colors">{icon}</span>
  </button>
);

/** The study behind the model: why the data split matters, and the thesis flowchart figure. */
export const ResearchSection: React.FC<ResearchSectionProps> = ({ onDownloadThesis, onOpenConsole }) => (
  <section id="research-section" className="w-full px-6 md:px-16 py-24 border-t border-rule">
    <div className="grid grid-cols-1 lg:grid-cols-2 gap-12 items-start">
      <div className="lg:[@media(min-height:720px)]:sticky lg:top-24">
        <h2 className="text-4xl md:text-5xl text-ink font-normal">Scientific Foundation</h2>
        <p className="m-0 mt-6 text-base text-ink-2 leading-relaxed">
          DermAI combines a CNN (ConvNeXt-Small) with a Vision Transformer (ViT-S/16). Data is split by lesion ID using GroupShuffleSplit.
        </p>

        <div className="mt-8 flex items-center gap-5 rounded-2xl bg-surface-low p-5">
          <p className="m-0 font-outfit text-4xl text-accent">39.49%</p>
          <p className="m-0 text-sm text-ink-2 leading-relaxed">of validation images leak into training with a random image-level split.</p>
        </div>

        <div className="mt-3 space-y-3">
          <ResourceLink title="Download CNN-Transformer thesis paper (MD)" note="BSIT-S26-001 • Bahria University" icon="download" onClick={onDownloadThesis} />
          <ResourceLink title="HAM10000 test set benchmark console" note="7 Diagnostic Pathology Classes" icon="north_east" onClick={onOpenConsole} />
        </div>
      </div>

      <figure className="m-0 rounded-3xl border border-rule bg-white p-4 md:p-6 overflow-hidden">
        <div className="flex items-center justify-between mb-4">
          <figcaption className="text-sm font-medium text-accent">Fig. 1: Dynamic Channel Gating Flowchart</figcaption>
          <a
            href="/images/flowchart.png"
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1.5 text-xs font-medium text-ink-2 hover:text-accent transition-colors"
            title="Open full resolution in new tab"
          >
            <span>Full resolution</span>
            <span className="material-symbols-outlined text-[16px]">open_in_new</span>
          </a>
        </div>

        <a
          href="/images/flowchart.png"
          target="_blank"
          rel="noopener noreferrer"
          className="group block overflow-hidden rounded-2xl border border-rule/50 bg-paper-2 hover:border-accent/40 transition-colors cursor-zoom-in"
        >
          <img
            src="/images/flowchart.png"
            alt="Fig. 1: Dynamic Channel Gating Flowchart"
            className="w-full h-auto max-h-[850px] object-contain mx-auto transition-transform duration-300 group-hover:scale-[1.01]"
            loading="lazy"
          />
        </a>
      </figure>
    </div>
  </section>
);
