import React, { useState, useEffect, useRef } from 'react';
import { Hero } from '../components/Landing/Hero';
import { CellsVideoSection } from '../components/Landing/CellsVideoSection';
import { MetricsSection } from '../components/Landing/MetricsSection';
import { PipelineSection } from '../components/Landing/PipelineSection';
import { ResearchSection } from '../components/Landing/ResearchSection';
import { SiteNav } from '../components/Common/SiteNav';
import { downloadThesis } from '../utils/downloadThesis';

interface LandingViewProps {
  onNavigateToInference: () => void;
  /** The section to open on, when arriving from another view. */
  initialSection?: string;
}

export const LandingView: React.FC<LandingViewProps> = ({ onNavigateToInference, initialSection }) => {
  const [heroActionsVisible, setHeroActionsVisible] = useState(true);
  const heroActionsRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (initialSection) document.querySelector(initialSection)?.scrollIntoView({ behavior: 'instant' });
  }, [initialSection]);

  // Launch console appears in one place at a time: the hero first, then the navbar.
  useEffect(() => {
    const actions = heroActionsRef.current;
    if (!actions) return;
    const observer = new IntersectionObserver(([entry]) => setHeroActionsVisible(entry.isIntersecting), {
      rootMargin: '-80px 0px 0px 0px',
    });
    observer.observe(actions);
    return () => observer.disconnect();
  }, []);

  return (
    <div className="bg-paper text-ink min-h-screen relative font-sans selection:bg-secondary-container selection:text-accent">
      
      <SiteNav
        onHome={() => window.scrollTo({ top: 0, behavior: 'smooth' })}
        action={{ label: 'Launch console', shortLabel: 'Launch', icon: 'arrow_forward', hidden: heroActionsVisible, onClick: onNavigateToInference }}
      />

      <Hero onLaunch={onNavigateToInference} actionsRef={heroActionsRef} />

      <main className="max-w-[1440px] mx-auto">

        <CellsVideoSection />

        <MetricsSection />

        <PipelineSection />

        <ResearchSection onDownloadThesis={downloadThesis} onOpenConsole={onNavigateToInference} />

        {/* Research disclaimer */}
        <aside className="full-bleed [--band:var(--color-warning-bg)] w-full px-6 md:px-16 py-4 bg-warning-bg border-y border-warning-border flex items-start gap-3 text-sm text-ink">
          <span className="material-symbols-outlined text-warning" aria-hidden="true">info</span>
          <p>
            <strong className="font-semibold">Research project only.</strong> DermAI is not a medical device and does not provide a medical diagnosis. Always consult a qualified dermatologist.
          </p>
        </aside>

      </main>

      {/* Footer */}
      <footer className="bg-paper text-ink w-full px-6 md:px-16 py-12 border-t border-rule flex flex-col lg:flex-row justify-between items-center max-w-[1440px] mx-auto gap-6">
        <div className="flex items-center gap-2.5">
          <span className="material-symbols-outlined text-accent" style={{ fontSize: '32px', fontVariationSettings: "'FILL' 0, 'wght' 200" }}>
            all_inclusive
          </span>
          <div className="text-2xl font-serif text-accent">
            DermAI
          </div>
        </div>

        <div className="flex flex-wrap justify-center gap-6 md:gap-8 text-xs text-ink-2 font-medium">
          <a href="#pipeline-section" className="inline-block py-3 -my-3 hover:text-accent transition-colors focus-visible:outline-2 focus-visible:outline-accent">
            Pipeline workflow
          </a>
          <a href="#metrics-section" className="inline-block py-3 -my-3 hover:text-accent transition-colors focus-visible:outline-2 focus-visible:outline-accent">
            Results
          </a>
        </div>

        <div className="text-xs text-ink-2 text-center lg:text-right font-medium">
          © 2026 DermAI Oncology. Bahria University Thesis BSIT-S26-001.
        </div>
      </footer>

    </div>
  );
};
