import { useState } from "react";

export interface BarRow {
  key: string;
  label: string;
  value: number;
  /** Text at the bar tip (one number). */
  display: string;
  /** Extra lines for the tooltip only; the same numbers are in the table view. */
  details?: string[];
}

interface Props {
  title: string;
  rows: BarRow[];
  max: number;
  ticks: number[];
  tickFormat?: (v: number) => string;
}

/**
 * Horizontal bar list: one hue, names on the rows, value at the tip, hairline grid, a baseline
 * at zero, and a hover/focus tooltip on each row. Every value is also in the metrics tables.
 */
export function BarList({ title, rows, max, ticks, tickFormat = String }: Props) {
  const [active, setActive] = useState<string | null>(null);
  const scale = (v: number) => `${Math.max(0, Math.min(1, max > 0 ? v / max : 0)) * 100}%`;
  return (
    <figure style={{ margin: 0 }} className="stack" aria-label={title}>
      <figcaption className="small" style={{ fontWeight: 650 }}>
        {title}
      </figcaption>
      <ul className="barlist">
        {rows.map((r) => (
          <li
            key={r.key}
            className="barlist__row"
            tabIndex={0}
            aria-label={`${r.label}: ${r.display}`}
            onPointerEnter={() => setActive(r.key)}
            onPointerLeave={() => setActive((a) => (a === r.key ? null : a))}
            onFocus={() => setActive(r.key)}
            onBlur={() => setActive((a) => (a === r.key ? null : a))}
          >
            <span className="barlist__label">{r.label}</span>
            <span className="barlist__plot" aria-hidden>
              {ticks.slice(1).map((t) => (
                <span key={t} className="barlist__grid" style={{ left: scale(t) }} />
              ))}
              <span className="barlist__bar" style={{ width: scale(r.value) }} />
            </span>
            <span className="barlist__value">{r.display}</span>
            {active === r.key && (
              <span className="tooltip" role="tooltip">
                <strong>{r.display}</strong>
                <span>
                  <span className="tooltip__key" />
                  {r.label}
                </span>
                {r.details?.map((d) => (
                  <span key={d} style={{ display: "block" }} className="muted">
                    {d}
                  </span>
                ))}
              </span>
            )}
          </li>
        ))}
      </ul>
      <div className="barlist__axis" aria-hidden>
        <span />
        <span className="barlist__ticks">
          {labelledTicks(ticks).map((t) => (
            <span key={t} style={{ left: scale(t) }}>
              {tickFormat(t)}
            </span>
          ))}
        </span>
        <span />
      </div>
    </figure>
  );
}

/** Gridlines go at every tick; labels only at the ends and an exact middle, so narrow plots never collide. */
export function labelledTicks(ticks: number[]): number[] {
  if (ticks.length <= 2) return ticks;
  const ends = [ticks[0]!, ticks[ticks.length - 1]!];
  return ticks.length % 2 === 1 ? [ends[0]!, ticks[(ticks.length - 1) / 2]!, ends[1]!] : ends;
}

/** Clean ticks for a latency axis: 0 and three round steps up to the max. */
export function niceTicks(maxValue: number): { max: number; ticks: number[] } {
  if (maxValue <= 0) return { max: 1, ticks: [0, 1] };
  const raw = maxValue / 4;
  const pow = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * pow).find((s) => s >= raw) ?? 10 * pow;
  const top = Math.ceil(maxValue / step) * step;
  const ticks: number[] = [];
  for (let t = 0; t <= top + step / 2; t += step) ticks.push(Number(t.toFixed(6)));
  return { max: top, ticks };
}
