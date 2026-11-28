import React, { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { AlertTriangle, ArrowLeft, CheckCircle2, Folder, FolderOpen, Images, RefreshCw, Search, X, XCircle } from 'lucide-react';
import { evaluateTestLesion, fetchGroupedLesions, fetchLesionThumbnails } from '../../api/gradioClient';
import { LESION_CLASSES } from '../../data/lesionClasses';
import type { EvaluationResult, GroupedLesionsResponse, LesionPreviewMap } from '../../types';
import { ResultReport } from './ResultReport';

const PAGE = 24;
const MAX_SELECTED = 6;
const CATEGORY_STYLES = {
  Malignant: 'bg-malignant-bg text-malignant',
  Premalignant: 'bg-premalignant-bg text-premalignant',
  Benign: 'bg-benign-bg text-benign',
};
const PANEL = 'rounded-3xl border border-rule bg-paper-2 p-5 md:p-6';
const BTN_PRIMARY =
  'py-3 px-6 bg-accent text-white text-sm font-medium rounded-xl hover:bg-primary-container transition-colors flex justify-center items-center gap-2 disabled:opacity-50 cursor-pointer whitespace-nowrap focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent';
const BTN_GHOST =
  'rounded-lg border border-rule bg-paper px-3 py-2 text-sm font-medium text-accent hover:bg-paper-2 transition-colors cursor-pointer disabled:opacity-50 focus-visible:outline-2 focus-visible:outline-accent';

/** "Melanoma (MEL)" -> "MEL" */
const codeOf = (label: string) => label.match(/\(([^)]+)\)\s*$/)?.[1].toUpperCase() ?? label.toUpperCase();

const usePreviews = (ids: string[], size = 160) =>
  useQuery<LesionPreviewMap>({
    queryKey: ['thumbs', size, ids.join(',')],
    queryFn: () => fetchLesionThumbnails(ids, size),
    enabled: ids.length > 0,
    staleTime: Infinity,
  });

const Thumb: React.FC<{ src?: string; alt: string; className?: string }> = ({ src, alt, className = '' }) =>
  src ? (
    <img src={src} alt={alt} loading="lazy" className={`bg-paper-3 object-cover ${className}`} />
  ) : (
    <div className={`bg-paper-3 motion-safe:animate-pulse ${className}`} aria-hidden="true" />
  );

/** One folder per disease class, with a strip of real lesions as its cover. */
const FolderGrid: React.FC<{ catalog: GroupedLesionsResponse; onOpen: (name: string) => void }> = ({ catalog, onOpen }) => {
  const entries = Object.entries(catalog);
  const coverIds = entries.flatMap(([, ids]) => ids.slice(0, 3));
  const covers = usePreviews(coverIds, 120);

  return (
    <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-4">
      {entries.map(([name, ids]) => {
        const code = codeOf(name);
        const category = LESION_CLASSES[code]?.category;
        return (
          <button
            key={name}
            onClick={() => onOpen(name)}
            className="group text-left rounded-3xl border border-rule bg-paper-2 p-4 hover:border-accent hover:bg-paper transition-colors cursor-pointer focus-visible:outline-2 focus-visible:outline-accent"
          >
            <div className="grid grid-cols-3 gap-1.5 overflow-hidden rounded-2xl">
              {ids.slice(0, 3).map((id) => (
                <Thumb key={id} src={covers.data?.[id]?.images[0]?.thumb} alt={`Lesion ${id}`} className="aspect-square w-full" />
              ))}
            </div>
            <div className="mt-3 flex items-start justify-between gap-2">
              <div className="min-w-0">
                <p className="m-0 flex items-center gap-2 text-sm font-semibold text-ink">
                  <Folder className="size-4 shrink-0 text-accent group-hover:hidden" />
                  <FolderOpen className="size-4 shrink-0 text-accent hidden group-hover:block" />
                  <span className="truncate">{LESION_CLASSES[code]?.name ?? name}</span>
                </p>
                <p className="m-0 mt-1 font-mono text-xs text-ink-2">
                  {code} · {ids.length} lesions
                </p>
              </div>
              {category && <span className={`shrink-0 rounded-full px-2 py-0.5 text-[11px] font-medium ${CATEGORY_STYLES[category]}`}>{category}</span>}
            </div>
          </button>
        );
      })}
    </div>
  );
};

/** Lesions inside one folder, loaded a page at a time. */
const LesionGrid: React.FC<{
  ids: string[];
  selected: string[];
  onToggle: (id: string) => void;
}> = ({ ids, selected, onToggle }) => {
  const [shown, setShown] = useState(PAGE);
  const visible = ids.slice(0, shown);
  // Fetch previews page by page so each request stays small.
  const pages = Array.from({ length: Math.ceil(visible.length / PAGE) }, (_, i) => visible.slice(i * PAGE, (i + 1) * PAGE));
  const p0 = usePreviews(pages[0] ?? []);
  const p1 = usePreviews(pages[1] ?? []);
  const p2 = usePreviews(pages[2] ?? []);
  const p3 = usePreviews(pages[3] ?? []);
  const rest = usePreviews(pages.slice(4).flat().slice(0, 48));
  const previews: LesionPreviewMap = { ...p0.data, ...p1.data, ...p2.data, ...p3.data, ...rest.data };

  return (
    <>
      <ul className="m-0 p-0 list-none grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6 gap-3">
        {visible.map((id) => {
          const isSelected = selected.includes(id);
          const p = previews[id];
          return (
            <li key={id}>
              <button
                onClick={() => onToggle(id)}
                aria-pressed={isSelected}
                className={`relative w-full overflow-hidden rounded-2xl border bg-paper text-left transition-colors cursor-pointer focus-visible:outline-2 focus-visible:outline-accent ${
                  isSelected ? 'border-accent ring-2 ring-accent' : 'border-rule hover:border-accent'
                }`}
              >
                <Thumb src={p?.images[0]?.thumb} alt={`Lesion ${id}`} className="aspect-square w-full" />
                {p && p.images.length > 1 && (
                  <span className="absolute right-2 top-2 flex items-center gap-1 rounded-full bg-ink/75 px-2 py-0.5 text-[11px] font-medium text-white">
                    <Images className="size-3" /> {p.images.length}
                  </span>
                )}
                {isSelected && (
                  <span className="absolute left-2 top-2 grid size-6 place-items-center rounded-full bg-accent text-white">
                    <CheckCircle2 className="size-4" />
                  </span>
                )}
                <span className="block px-2.5 py-2 font-mono text-[11px] text-ink-2">{id}</span>
              </button>
            </li>
          );
        })}
      </ul>
      {shown < ids.length && (
        <div className="mt-4 flex justify-center">
          <button onClick={() => setShown((n) => n + PAGE)} className={BTN_GHOST}>
            Show more ({ids.length - shown} left)
          </button>
        </div>
      )}
    </>
  );
};

/** Every image of every selected lesion, grouped by lesion. */
const SelectionPreview: React.FC<{
  ids: string[];
  results: Record<string, EvaluationResult | 'error'>;
  onRemove: (id: string) => void;
}> = ({ ids, results, onRemove }) => {
  const previews = usePreviews(ids, 320);
  return (
    <div className="space-y-4">
      {ids.map((id) => {
        const p = previews.data?.[id];
        const r = results[id];
        return (
          <div key={id} className="rounded-2xl border border-rule bg-paper p-3">
            <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
              <p className="m-0 flex flex-wrap items-center gap-2 text-sm">
                <span className="font-mono font-semibold text-accent">{id}</span>
                {p && <span className="text-xs text-ink-2">{p.images.length} {p.images.length === 1 ? 'image' : 'images'}</span>}
                {r && r !== 'error' && (
                  <span className={`flex items-center gap-1 text-xs font-semibold ${r.isCorrect ? 'text-benign' : 'text-malignant'}`}>
                    {r.isCorrect ? <CheckCircle2 className="size-3.5" /> : <XCircle className="size-3.5" />}
                    {r.predictedCode} {r.probabilities[0]?.pct.toFixed(1)}% · truth {r.trueCode}
                  </span>
                )}
                {r === 'error' && <span className="text-xs font-semibold text-warning">Evaluation failed</span>}
              </p>
              <button onClick={() => onRemove(id)} aria-label={`Remove ${id}`} className="cursor-pointer text-muted hover:text-ink">
                <X className="size-4" />
              </button>
            </div>
            <div className="flex gap-2 overflow-x-auto">
              {(p?.images ?? [{ image_id: '', thumb: '' }]).map((img, i) => (
                <figure key={img.image_id || i} className="m-0 shrink-0">
                  <Thumb src={img.thumb || undefined} alt={`${id} image ${i + 1}`} className="h-32 w-40 rounded-xl" />
                  {img.image_id && <figcaption className="mt-1 font-mono text-[10px] text-ink-2">{img.image_id}</figcaption>}
                </figure>
              ))}
            </div>
          </div>
        );
      })}
    </div>
  );
};

export const TestSetBrowser: React.FC = () => {
  const [folder, setFolder] = useState<string | null>(null);
  const [selected, setSelected] = useState<string[]>([]);
  const [results, setResults] = useState<Record<string, EvaluationResult | 'error'>>({});
  const [running, setRunning] = useState<string | null>(null);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [query, setQuery] = useState('');
  const [notice, setNotice] = useState<string | null>(null);

  const catalog = useQuery<GroupedLesionsResponse>({
    queryKey: ['groupedLesions'],
    queryFn: fetchGroupedLesions,
    staleTime: 1000 * 60 * 10,
  });

  const toggle = (id: string) => {
    setNotice(null);
    if (selected.includes(id)) {
      setSelected(selected.filter((x) => x !== id));
      if (activeId === id) setActiveId(null);
    } else if (selected.length >= MAX_SELECTED) {
      setNotice(`You can compare up to ${MAX_SELECTED} lesions at once.`);
    } else {
      setSelected([...selected, id]);
    }
  };

  const remove = (id: string) => {
    setSelected((prev) => prev.filter((x) => x !== id));
    if (activeId === id) setActiveId(null);
  };

  const findLesion = (e: React.FormEvent) => {
    e.preventDefault();
    const id = query.trim().toUpperCase();
    const hit = Object.entries(catalog.data ?? {}).find(([, ids]) => ids.includes(id));
    if (!hit) {
      setNotice(`No test lesion called ${id || '…'}.`);
      return;
    }
    setFolder(hit[0]);
    if (!selected.includes(id)) toggle(id);
    setQuery('');
  };

  const classify = async () => {
    setActiveId(null);
    for (const id of selected) {
      if (results[id] && results[id] !== 'error') continue;
      setRunning(id);
      try {
        const r = await evaluateTestLesion(id);
        setResults((prev) => ({ ...prev, [id]: r }));
      } catch (err) {
        console.error('Failed to evaluate', id, err);
        setResults((prev) => ({ ...prev, [id]: 'error' }));
      }
    }
    setRunning(null);
    if (selected.length === 1) setActiveId(selected[0]);
  };

  if (catalog.isError && !catalog.data) {
    return (
      <div role="alert" className="rounded-3xl border border-warning-border bg-warning-bg p-6">
        <p className="m-0 flex items-center gap-2 text-sm font-semibold text-ink">
          <AlertTriangle className="h-4 w-4 text-warning" /> Could not load the test lesions
        </p>
        <p className="m-0 mt-2 text-sm text-ink-2">The model server may be waking up or busy.</p>
        <button onClick={() => catalog.refetch()} className={`mt-4 ${BTN_GHOST}`}>
          Try again
        </button>
      </div>
    );
  }

  const folderIds = folder ? catalog.data?.[folder] ?? [] : [];
  const done = selected.filter((id) => results[id] && results[id] !== 'error');
  const correct = done.filter((id) => (results[id] as EvaluationResult).isCorrect).length;
  const active = activeId && results[activeId] && results[activeId] !== 'error' ? (results[activeId] as EvaluationResult) : null;
  const total = Object.values(catalog.data ?? {}).reduce((n, ids) => n + ids.length, 0);

  return (
    <div className="space-y-5">
      <section className={PANEL}>
        <div className="mb-4 flex flex-col gap-3 md:flex-row md:items-center md:justify-between">
          <nav aria-label="Folder path" className="flex items-center gap-2 text-sm">
            {folder ? (
              <>
                <button onClick={() => setFolder(null)} className="flex items-center gap-1 font-medium text-accent hover:underline cursor-pointer">
                  <ArrowLeft className="size-4" /> Test set
                </button>
                <span className="text-ink-2">/</span>
                <span className="font-semibold text-ink">{LESION_CLASSES[codeOf(folder)]?.name ?? folder}</span>
                <span className="text-xs text-ink-2">({folderIds.length})</span>
              </>
            ) : (
              <span className="font-semibold text-ink">
                Held-out test set{catalog.data ? ` · ${total} lesions in ${Object.keys(catalog.data).length} folders` : ''}
              </span>
            )}
          </nav>
          <form onSubmit={findLesion} className="flex items-center gap-2">
            <label htmlFor="lesion-search" className="sr-only">
              Find lesion by ID
            </label>
            <div className="relative">
              <Search className="pointer-events-none absolute left-3 top-1/2 size-4 -translate-y-1/2 text-muted" />
              <input
                id="lesion-search"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="HAM_0000239"
                className="w-48 rounded-xl border border-rule bg-paper py-2 pl-9 pr-3 font-mono text-sm text-accent focus:border-accent focus:outline-none"
              />
            </div>
            <button type="submit" className={BTN_GHOST} disabled={!catalog.data}>
              Find
            </button>
          </form>
        </div>

        {!catalog.data ? (
          <div className="flex flex-col items-center py-16 text-center">
            <RefreshCw className="mb-3 size-7 text-accent motion-safe:animate-spin" />
            <p className="m-0 text-sm font-medium text-accent">Loading test lesions…</p>
            <p className="m-0 mt-1 text-xs text-muted">This can take longer if the model server is waking up.</p>
          </div>
        ) : folder ? (
          <LesionGrid key={folder} ids={folderIds} selected={selected} onToggle={toggle} />
        ) : (
          <FolderGrid catalog={catalog.data} onOpen={setFolder} />
        )}
        {notice && <p className="m-0 mt-3 text-xs text-warning">{notice}</p>}
        {catalog.data && !folder && <p className="m-0 mt-4 text-xs text-ink-2">Open a folder, then click lesions to preview and classify them.</p>}
      </section>

      {selected.length > 0 && (
        <section className={PANEL}>
          <div className="mb-4 flex flex-col gap-3 md:flex-row md:items-center md:justify-between">
            <div>
              <h2 className="m-0 font-body text-base font-semibold text-ink">
                Selected {selected.length === 1 ? 'lesion' : `lesions (${selected.length}/${MAX_SELECTED})`}
              </h2>
              <p className="m-0 mt-1 text-xs text-ink-2">
                {done.length > 0
                  ? `${correct} of ${done.length} classified correctly.`
                  : 'Preview every image, then classify. Images of the same lesion are averaged.'}
              </p>
            </div>
            <div className="flex gap-2">
              <button onClick={() => { setSelected([]); setActiveId(null); }} className={BTN_GHOST} disabled={!!running}>
                Clear
              </button>
              <button onClick={classify} disabled={!!running} className={`md:w-56 ${BTN_PRIMARY}`}>
                {running ? (
                  <>
                    <RefreshCw className="size-4 motion-safe:animate-spin" /> Classifying {running}…
                  </>
                ) : (
                  <>Classify {selected.length === 1 ? 'lesion' : `${selected.length} lesions`}</>
                )}
              </button>
            </div>
          </div>

          <SelectionPreview ids={selected} results={results} onRemove={remove} />

          {done.length > 0 && (
            <div className="mt-4 flex flex-wrap gap-2">
              {done.map((id) => (
                <button
                  key={id}
                  onClick={() => setActiveId(activeId === id ? null : id)}
                  className={`${BTN_GHOST} ${activeId === id ? 'border-accent bg-secondary-container' : ''}`}
                >
                  {activeId === id ? 'Hide' : 'Full report'} · <span className="font-mono">{id}</span>
                </button>
              ))}
            </div>
          )}
        </section>
      )}

      {active && <ResultReport key={active.lesionId} result={active} />}
    </div>
  );
};
