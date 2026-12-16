import { useId, useState } from "react";
import type { Citation } from "../types";
import { formatPages } from "../format";

export function CitationList({ citations }: { citations: Citation[] }) {
  return (
    <ul className="citations">
      {citations.map((c) => (
        <li key={c.chunk_id} className="citation">
          <div className="citation__meta">
            <strong>{c.title}</strong> · {c.section}
            {c.date ? ` · ${c.date}` : " · undated"}
            {formatPages(c.page_start, c.page_end)}
          </div>
          <blockquote>“{c.quote}”</blockquote>
          <div className="tiny muted mono">{c.chunk_id}</div>
        </li>
      ))}
    </ul>
  );
}

/** Collapsed by default; the toggle names how many sources back the value. */
export function ExpandableCitations({ citations, label = "source" }: { citations: Citation[]; label?: string }) {
  const [open, setOpen] = useState(false);
  const id = useId();
  if (!citations.length) return <span className="tiny muted">No citation</span>;
  const n = citations.length;
  return (
    <div>
      <button type="button" className="btn--link btn" aria-expanded={open} aria-controls={id} onClick={() => setOpen((v) => !v)}>
        {open ? "Hide" : "Show"} {n} {label}
        {n === 1 ? "" : "s"}
      </button>
      {open && (
        <div id={id}>
          <CitationList citations={citations} />
        </div>
      )}
    </div>
  );
}
