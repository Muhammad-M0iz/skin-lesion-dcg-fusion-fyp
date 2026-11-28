import React, { useState } from 'react';
import { SiteNav } from '../components/Common/SiteNav';
import { UploadConsole } from '../components/Inference/UploadConsole';
import { TestSetBrowser } from '../components/Inference/TestSetBrowser';

interface InferenceViewProps {
  onNavigateToLanding: (section?: string) => void;
}

const MODES = [
  ['upload', 'Upload image'],
  ['test', 'Held-out test set'],
] as const;

export const InferenceView: React.FC<InferenceViewProps> = ({ onNavigateToLanding }) => {
  const [mode, setMode] = useState<'upload' | 'test'>('upload');

  return (
    <div className="min-h-screen bg-paper text-ink font-sans flex flex-col relative selection:bg-secondary-container selection:text-accent">
      <div className="absolute top-0 right-0 w-[min(500px,100%)] h-[500px] pointer-events-none overflow-hidden opacity-10 z-0">
        <img alt="" className="w-full h-full object-contain [filter:hue-rotate(-115deg)_saturate(0.55)]" src="/hero-organism.webp" />
      </div>

      <SiteNav
        solid
        onHome={() => onNavigateToLanding()}
        onSection={onNavigateToLanding}
        action={{ label: 'Home', icon: 'arrow_back', iconFirst: true, onClick: () => onNavigateToLanding() }}
      />

      <main className="flex-1 w-full min-h-screen bg-paper relative z-10 px-4 sm:px-6 md:px-16 py-10 pb-24 max-w-[1440px] mx-auto">
        <header className="mb-8 border-b border-rule/40 pb-6">
          <h1 className="text-4xl md:text-5xl text-ink tracking-tight font-normal">DermAI Inference Lab</h1>
          <p className="text-ink-2 text-sm mt-1">Dynamic Channel Gating Diagnostic Evaluation Console</p>
        </header>

        <div role="tablist" aria-label="Input source" className="mb-5 inline-flex rounded-xl border border-rule bg-paper-2 p-1 text-sm font-medium">
          {MODES.map(([id, label]) => (
            <button
              key={id}
              role="tab"
              aria-selected={mode === id}
              onClick={() => setMode(id)}
              className={`rounded-lg px-4 py-2 cursor-pointer transition-colors focus-visible:outline-2 focus-visible:outline-accent ${
                mode === id ? 'bg-accent text-white' : 'text-ink-2 hover:text-ink'
              }`}
            >
              {label}
            </button>
          ))}
        </div>

        {/* Both stay mounted so switching tabs keeps uploads, selections and results. */}
        <div hidden={mode !== 'upload'}>
          <UploadConsole />
        </div>
        <div hidden={mode !== 'test'}>
          <TestSetBrowser />
        </div>
      </main>
    </div>
  );
};
