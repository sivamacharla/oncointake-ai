export const fmt3 = (v: number | null | undefined) => (v === null || v === undefined ? "–" : v.toFixed(3));
export const pct = (v: number | null | undefined, digits = 0) => (v === null || v === undefined ? "–" : `${(v * 100).toFixed(digits)}%`);

export function ms(v: number | null | undefined): string {
  if (v === null || v === undefined) return "–";
  if (v < 1) return `${v.toFixed(2)} ms`;
  if (v < 100) return `${v.toFixed(1)} ms`;
  return `${Math.round(v).toLocaleString()} ms`;
}

export function formatPages(start: number | null, end: number | null): string {
  if (start === null) return "";
  return end !== null && end !== start ? ` · pp. ${start}–${end}` : ` · p. ${start}`;
}

/** Decimal units, matching how the server's limit is configured (5,000,000 bytes = 5 MB). */
export function bytes(n: number): string {
  if (n < 1000) return `${n} B`;
  if (n < 1_000_000) return `${(n / 1000).toFixed(1)} KB`;
  return `${(n / 1_000_000).toFixed(1).replace(/\.0$/, "")} MB`;
}

export const humanize = (s: string) => s.replace(/_/g, " ").replace(/^\w/, (c) => c.toUpperCase());
