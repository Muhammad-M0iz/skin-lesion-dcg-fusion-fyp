import React, { useEffect, useRef, useState } from 'react';
import { downloadThesis } from '../../utils/downloadThesis';

const NAV_LINKS = [
  { href: '#metrics-section', label: 'Results' },
  { href: '#pipeline-section', label: 'Pipeline' },
  { href: '#research-section', label: 'Study' },
];

interface SiteNavProps {
  onHome: () => void;
  /** Set where the sections are on another view; otherwise the links are plain in-page anchors. */
  onSection?: (href: string) => void;
  /** Keeps the bar solid. By default it is see-through at the top of the page, for the hero behind it. */
  solid?: boolean;
  action: {
    label: string;
    /** Shown instead of the label on very small phones. */
    shortLabel?: string;
    icon: string;
    iconFirst?: boolean;
    hidden?: boolean;
    onClick: () => void;
  };
}

/** The one navbar, shared by the landing page and the console. */
export const SiteNav: React.FC<SiteNavProps> = ({ onHome, onSection, solid, action }) => {
  const [scrolledToTop, setScrolledToTop] = useState(true);
  const [menuOpen, setMenuOpen] = useState(false);
  const navRef = useRef<HTMLElement>(null);

  useEffect(() => {
    const update = () => setScrolledToTop(window.scrollY < 16);
    update();
    window.addEventListener('scroll', update, { passive: true });
    return () => window.removeEventListener('scroll', update);
  }, []);

  // The menu closes on Escape and on any press outside the navbar.
  useEffect(() => {
    if (!menuOpen) return;
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') setMenuOpen(false);
    };
    const onPress = (event: PointerEvent) => {
      if (!navRef.current?.contains(event.target as Node)) setMenuOpen(false);
    };
    document.addEventListener('keydown', onKey);
    document.addEventListener('pointerdown', onPress);
    return () => {
      document.removeEventListener('keydown', onKey);
      document.removeEventListener('pointerdown', onPress);
    };
  }, [menuOpen]);

  const seeThrough = scrolledToTop && !solid;
  const followLink = (event: React.MouseEvent, href: string) => {
    setMenuOpen(false);
    if (onSection) {
      event.preventDefault();
      onSection(href);
    }
  };
  const icon = <span className="material-symbols-outlined text-sm max-sm:hidden!">{action.icon}</span>;

  return (
    <nav ref={navRef} className={`sticky [@media(max-height:480px)]:relative top-0 z-40 w-full h-20 px-2 md:px-3 border-b transition-colors duration-300 motion-reduce:transition-none ${seeThrough ? 'bg-transparent border-transparent' : 'bg-paper border-rule'}`}>
      <div className="h-full max-w-[1440px] mx-auto px-5 md:px-14 grid grid-cols-[1fr_auto] lg:grid-cols-[1fr_auto_1fr] items-center gap-4 font-body">
        <button onClick={onHome} aria-label="DermAI home" className="flex items-center gap-2.5 cursor-pointer justify-self-start focus-visible:outline-2 focus-visible:outline-accent">
          <span className="material-symbols-outlined text-accent max-[380px]:hidden!" style={{ fontSize: '32px', fontVariationSettings: "'FILL' 0, 'wght' 200" }}>
            all_inclusive
          </span>
          <span className="text-2xl sm:text-3xl font-serif! text-accent tracking-tight font-normal">
            DermAI
          </span>
        </button>

        <div className={`hidden lg:flex items-center gap-2 rounded-full p-1 transition-colors duration-300 ${seeThrough ? 'bg-white/45' : 'bg-paper-2'}`}>
          {NAV_LINKS.map((link) => (
            <a
              key={link.href}
              href={link.href}
              onClick={(event) => followLink(event, link.href)}
              className="px-6 py-2.5 [@media(pointer:coarse)]:py-3.5 rounded-full font-mono text-xs uppercase tracking-[0.06em] text-ink transition-colors whitespace-nowrap focus-visible:outline-2 focus-visible:outline-accent hover:bg-white"
            >
              {link.label}
            </a>
          ))}
          <button onClick={downloadThesis} className="px-6 py-2.5 [@media(pointer:coarse)]:py-3.5 rounded-full font-mono text-xs uppercase tracking-[0.06em] text-ink transition-colors whitespace-nowrap focus-visible:outline-2 focus-visible:outline-accent hover:bg-white flex items-center gap-1.5 cursor-pointer font-mono! text-xs!">
            <span>Thesis</span>
            <span className="material-symbols-outlined text-sm">download</span>
          </button>
        </div>

        <div className="justify-self-end flex items-center gap-2">
          <button
            onClick={action.onClick}
            className={`min-h-11 px-4 sm:px-5 py-2.5 rounded-full bg-accent text-white text-sm hover:bg-primary-container transition-[opacity,visibility,background-color] duration-300 flex items-center gap-2 cursor-pointer font-medium whitespace-nowrap focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent ${action.hidden ? 'invisible opacity-0' : 'opacity-100'}`}
          >
            {action.iconFirst && icon}
            {action.shortLabel ? (
              <>
                <span className="min-[401px]:hidden">{action.shortLabel}</span>
                <span className="max-[400px]:hidden">{action.label}</span>
              </>
            ) : (
              <span>{action.label}</span>
            )}
            {!action.iconFirst && icon}
          </button>

          <button
            onClick={() => setMenuOpen((open) => !open)}
            aria-expanded={menuOpen}
            aria-controls="site-menu"
            aria-label={menuOpen ? 'Close menu' : 'Open menu'}
            className="lg:hidden! grid place-items-center size-11 rounded-full bg-paper-2 text-ink cursor-pointer focus-visible:outline-2 focus-visible:outline-accent"
          >
            <span className="material-symbols-outlined">{menuOpen ? 'close' : 'menu'}</span>
          </button>
        </div>
      </div>

      {menuOpen && (
        <div id="site-menu" className="lg:hidden absolute inset-x-2 md:inset-x-3 top-full mt-1 rounded-2xl border border-rule bg-paper p-2 shadow-lg font-body">
          {NAV_LINKS.map((link) => (
            <a
              key={link.href}
              href={link.href}
              onClick={(event) => followLink(event, link.href)}
              className="block rounded-xl px-4 py-3 text-base text-ink hover:bg-paper-2 focus-visible:outline-2 focus-visible:outline-accent"
            >
              {link.label}
            </a>
          ))}
          <button
            onClick={() => {
              setMenuOpen(false);
              downloadThesis();
            }}
            className="w-full flex items-center justify-between rounded-xl px-4 py-3 text-base text-ink hover:bg-paper-2 cursor-pointer focus-visible:outline-2 focus-visible:outline-accent"
          >
            <span>Thesis</span>
            <span className="material-symbols-outlined text-lg!">download</span>
          </button>
        </div>
      )}
    </nav>
  );
};
