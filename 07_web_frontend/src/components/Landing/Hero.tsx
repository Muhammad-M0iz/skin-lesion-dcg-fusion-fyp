import React from 'react';
import { LESION_ACCURACY_PCT, MACRO_F1_PCT } from '../../data/modelScores';

interface HeroProps {
  onLaunch: () => void;
  /** Lets the navbar show its own Launch console button only once this one has scrolled away. */
  actionsRef: React.RefObject<HTMLDivElement | null>;
}

const STATS = [
  { label: 'Lesion accuracy', value: LESION_ACCURACY_PCT.toFixed(2) },
  { label: 'Macro-F1, 7 types', value: MACRO_F1_PCT.toFixed(2) },
];

const PHOTOS = [
  {
    src: '/images/hero-doctor-exam.jpg',
    alt: "A doctor in a white coat examining a seated patient's skin with a handheld device attached to a tablet",
    position: 'object-[62%_38%]',
  },
  {
    src: '/images/hero-neck-mole-check.jpg',
    alt: "A gloved hand holding a magnifying glass over moles on a patient's neck",
    position: 'object-center',
  },
  {
    src: '/images/hero-doctor-tablet.jpg',
    alt: 'A smiling doctor in a white coat holding a tablet while checking a patient',
    position: 'object-[66%_25%]',
  },
  {
    src: '/images/hero-device-closeup.jpg',
    alt: 'A gloved hand holding a skin examination device attached to a tablet',
    position: 'object-center',
  },
];

// Staggered entrance order. The .hero-rise class skips the animation under reduced motion.
const delay = (order: number) => ({ animationDelay: `${120 + order * 90}ms` });

/** The opening panel: the message on the left, a continuously rotating stack of photos on the right. */
export const Hero: React.FC<HeroProps> = ({ onLaunch, actionsRef }) => {
  return (
    <div className="px-2 md:px-3 pt-2 md:pt-3 pb-2 md:pb-3 -mt-20">
      <section
        aria-labelledby="hero-heading"
        className="hero-panel overflow-hidden rounded-[20px] md:rounded-[28px] font-body lg:h-[calc(100svh-1.5rem)] lg:min-h-[640px] lg:max-h-[min(960px,58vw)]"
      >
        <div className="h-full max-w-[1440px] mx-auto px-5 md:px-14 pt-24 pb-5 md:pb-10 lg:pt-20 flex flex-col gap-8 lg:grid lg:grid-cols-[40%_minmax(0,1fr)] lg:gap-10 lg:items-center">
          <div>
            <div style={delay(0)} className="hero-rise flex items-center gap-3 mb-5 text-sm text-ink-2 font-medium">
              <span className="grid place-items-center size-12 rounded-full bg-white shadow-[0_2px_10px_rgb(20_35_43_/_0.08)]">
                <img src="/images/bahria-logo-sm.png" width={144} height={144} alt="" className="size-9 object-contain" />
              </span>
              <span>Bahria University thesis project</span>
            </div>
            <h1
              id="hero-heading"
              style={delay(1)}
              className="hero-rise font-outfit text-[clamp(2.625rem,min(4.3vw,9svh),4rem)] leading-[1.06] tracking-[-0.015em] text-ink font-normal"
            >
              AI that helps doctors identify <em className="block font-display font-normal tracking-[-0.02em] text-accent">skin cancer.</em>
            </h1>
            <p style={delay(2)} className="hero-rise mt-6 text-[1.0625rem] md:text-lg text-ink-2 leading-[1.6] max-w-[27rem]">
              DermAI classifies skin lesion images into 7 types, from benign moles to melanoma.
            </p>
            <div ref={actionsRef} style={delay(3)} className="hero-rise flex mt-8">
              <button
                onClick={onLaunch}
                className="group px-6 py-3.5 rounded-full bg-ink text-white text-sm hover:bg-accent transition-colors flex items-center gap-2.5 cursor-pointer font-medium whitespace-nowrap focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent"
              >
                <span>Launch console</span>
                <span className="material-symbols-outlined text-base transition-transform duration-300 group-hover:translate-x-0.5">arrow_forward</span>
              </button>
            </div>
          </div>

          <div style={delay(2)} className="hero-rise relative min-h-0 lg:h-full w-full max-lg:max-w-2xl max-lg:mx-auto">
            <div className="hero-stack aspect-square sm:aspect-[4/3] lg:aspect-auto lg:h-full">
              {PHOTOS.map((photo, index) => (
                <div key={photo.src} data-slot={index} className="hero-stack-card">
                  <div className="w-full h-full overflow-hidden rounded-xl md:rounded-2xl">
                    <img
                      src={photo.src}
                      alt={photo.alt}
                      fetchPriority={index === 0 ? 'high' : undefined}
                      className={`hero-stack-photo w-full h-full object-cover ${photo.position}`}
                    />
                  </div>
                </div>
              ))}
            </div>

            <div style={delay(5)} className="hero-rise relative z-10 mt-3 sm:mt-0 sm:absolute sm:left-0 sm:bottom-2 rounded-2xl bg-white/90 backdrop-blur-md p-4 md:p-5 shadow-[0_10px_34px_rgb(20_35_43_/_0.16)]">
              <dl className="m-0 flex gap-6">
                {STATS.map((stat) => (
                  <div key={stat.label}>
                    <dt className="font-mono text-[11px] uppercase tracking-[0.08em] text-ink-2 mb-1.5">{stat.label}</dt>
                    <dd className="m-0 text-[clamp(1.75rem,2.4vw,2.25rem)] leading-none tracking-[-0.015em] font-outfit text-ink num">
                      {stat.value}
                      <span className="text-[0.6em] ml-0.5 align-[0.3em] text-ink-2">%</span>
                    </dd>
                  </div>
                ))}
              </dl>
              <p className="m-0 mt-3 font-mono text-[11px] text-ink-2">Tested on 747 lesions (999 images)</p>
            </div>
          </div>
        </div>
      </section>
    </div>
  );
};
