import React, { useEffect, useRef, useState } from 'react';

type Status = 'Malignant' | 'Premalignant' | 'Benign';

interface LesionClass {
  code: string;
  name: string;
  status: Status;
  /** Lesion-level F1 for the final Enhanced DCG model, from thesis Table 5.6. */
  f1: number;
}

const LEFT_CLASSES: LesionClass[] = [
  { code: 'MEL', name: 'Melanoma', status: 'Malignant', f1: 0.74 },
  { code: 'BCC', name: 'Basal Cell Carcinoma', status: 'Malignant', f1: 0.89 },
  { code: 'AKIEC', name: 'Actinic Keratoses / Intraepithelial Carcinoma', status: 'Premalignant', f1: 0.81 },
  { code: 'DF', name: 'Dermatofibroma', status: 'Benign', f1: 0.67 },
];

const RIGHT_CLASSES: LesionClass[] = [
  { code: 'NV', name: 'Melanocytic Nevi', status: 'Benign', f1: 0.97 },
  { code: 'BKL', name: 'Benign Keratosis-like Lesions', status: 'Benign', f1: 0.91 },
  { code: 'VASC', name: 'Vascular Lesions', status: 'Benign', f1: 0.93 },
];

const STATUS_STYLES: Record<Status, { ring: string; text: string }> = {
  Malignant: { ring: 'stroke-malignant', text: 'text-malignant' },
  Premalignant: { ring: 'stroke-premalignant', text: 'text-premalignant' },
  Benign: { ring: 'stroke-benign', text: 'text-benign' },
};

const RING_RADIUS = 25;
const RING_LENGTH = 2 * Math.PI * RING_RADIUS;

const ClassScore: React.FC<{ item: LesionClass; visible: boolean; delay: number }> = ({ item, visible, delay }) => {
  const styles = STATUS_STYLES[item.status];
  return (
    <li className="flex items-center gap-3">
      <div className="relative w-[60px] h-[60px] shrink-0">
        <svg viewBox="0 0 60 60" className="w-full h-full -rotate-90" aria-hidden="true">
          <circle cx="30" cy="30" r={RING_RADIUS} fill="none" strokeWidth="4" className="stroke-paper-3" />
          <circle
            cx="30"
            cy="30"
            r={RING_RADIUS}
            fill="none"
            strokeWidth="4"
            strokeLinecap="round"
            strokeDasharray={RING_LENGTH}
            strokeDashoffset={visible ? RING_LENGTH * (1 - item.f1) : RING_LENGTH}
            className={styles.ring}
            style={{ transition: `stroke-dashoffset 1.2s var(--ease-out) ${delay}ms` }}
          />
        </svg>
        <span className="absolute inset-0 flex items-center justify-center text-sm font-semibold text-ink num">
          {item.f1.toFixed(2)}
        </span>
      </div>
      <div className="min-w-0">
        <p className="text-sm font-semibold text-ink leading-tight">{item.code}</p>
        <p className="text-xs text-ink-2 leading-snug">{item.name}</p>
        <p className={`text-xs font-medium ${styles.text}`}>{item.status}</p>
      </div>
    </li>
  );
};

/**
 * Looping cancer cell animation with the model's per-class scores around it. The
 * video only downloads and plays while on screen, and stays on its still poster
 * for visitors who prefer reduced motion.
 */
export const CellsVideoSection: React.FC = () => {
  const sectionRef = useRef<HTMLElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const [ringsVisible, setRingsVisible] = useState(false);

  useEffect(() => {
    const section = sectionRef.current;
    const video = videoRef.current;
    if (!section || !video) return;
    const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    const observer = new IntersectionObserver(
      ([entry]) => {
        if (entry.isIntersecting) {
          setRingsVisible(true);
          // Browsers may refuse autoplay (e.g. data saver); the poster then stays visible.
          if (!reducedMotion) video.play().catch(() => undefined);
        } else {
          video.pause();
        }
      },
      { threshold: 0.15 },
    );
    observer.observe(section);
    return () => observer.disconnect();
  }, []);

  return (
    <section ref={sectionRef} className="w-full px-6 md:px-16 py-16 md:py-20 border-t border-rule/60 bg-paper">
      <div className="text-center mb-8 lg:mb-4">
        <h2 className="mx-auto text-[clamp(2rem,3.4vw,3.25rem)] leading-[1.08] tracking-tight text-ink font-normal">
          Some lesions look harmless. Some are not.
        </h2>
        <p className="mx-auto mt-4 text-sm md:text-base text-ink-2 leading-relaxed max-w-2xl">
          A benign mole and a melanoma can look alike. DermAI classifies every lesion into one of 7 types, to give
          doctors a second look.
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-center">
        <ul className="order-2 lg:order-1 lg:col-span-3 m-0 p-0 list-none grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-1 gap-6">
          {LEFT_CLASSES.map((item, i) => (
            <ClassScore key={item.code} item={item} visible={ringsVisible} delay={i * 120} />
          ))}
        </ul>

        <figure className="order-1 lg:order-2 lg:col-span-6 m-0">
          <video
            ref={videoRef}
            src="/videos/cancer-cells.mp4"
            poster="/videos/cancer-cells-poster.jpg"
            muted
            loop
            playsInline
            preload="none"
            width={1080}
            height={1080}
            aria-label="Animated illustration: copper-coloured cancer cells spreading among pale healthy cells, with small clusters breaking away"
            className="w-full max-w-[560px] h-auto mx-auto aspect-square [mask-image:linear-gradient(to_bottom,transparent,black_16%)]"
          />
        </figure>

        <ul className="order-3 lg:col-span-3 m-0 p-0 list-none grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-1 gap-6">
          {RIGHT_CLASSES.map((item, i) => (
            <ClassScore key={item.code} item={item} visible={ringsVisible} delay={(i + 4) * 120} />
          ))}
        </ul>
      </div>

      <p className="mx-auto mt-8 text-xs text-ink-2 text-center max-w-3xl leading-relaxed">
        Rings show the F1 score per class at lesion level on 747 test lesions, not accuracy. DF had only 6 test lesions.
        The animation is an artistic illustration, not medical imagery.
      </p>
    </section>
  );
};
