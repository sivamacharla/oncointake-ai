import type { FieldStatus } from "../types";

export const STATUS_LABELS: Record<FieldStatus, string> = {
  documented: "Documented",
  none_identified: "None identified",
  pending: "Pending",
  missing: "Missing",
  conflict: "Conflict",
  user_confirmed: "Patient-confirmed",
};

const STATUS_COLOR: Record<FieldStatus, string> = {
  documented: "var(--good)",
  none_identified: "var(--good)",
  pending: "var(--warning)",
  missing: "var(--serious)",
  conflict: "var(--critical)",
  user_confirmed: "var(--confirmed)",
};

/** Each status has its own shape so state never depends on colour alone. */
export function StatusIcon({ status, size = 14 }: { status: FieldStatus; size?: number }) {
  const color = STATUS_COLOR[status];
  const common = { width: size, height: size, viewBox: "0 0 16 16", "aria-hidden": true } as const;
  switch (status) {
    case "documented":
    case "none_identified":
      return (
        <svg {...common}>
          <circle cx="8" cy="8" r="7" fill={color} />
          <path d="M4.6 8.3l2.2 2.2 4.6-4.8" stroke="#fff" strokeWidth="1.8" fill="none" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      );
    case "pending":
      return (
        <svg {...common}>
          <circle cx="8" cy="8" r="7" fill={color} />
          <path d="M8 4.3V8l2.4 1.6" stroke="#0b0b0b" strokeWidth="1.7" fill="none" strokeLinecap="round" />
        </svg>
      );
    case "missing":
      return (
        <svg {...common}>
          <circle cx="8" cy="8" r="6" fill="none" stroke={color} strokeWidth="2.2" strokeDasharray="3 2.2" />
        </svg>
      );
    case "conflict":
      return (
        <svg {...common}>
          <path d="M8 1.2l7 13.2H1z" fill={color} />
          <path d="M8 6v3.6" stroke="#fff" strokeWidth="1.7" strokeLinecap="round" />
          <circle cx="8" cy="11.9" r="1" fill="#fff" />
        </svg>
      );
    case "user_confirmed":
      return (
        <svg {...common}>
          <rect x="1" y="1" width="14" height="14" rx="4" fill={color} />
          <circle cx="8" cy="6" r="2.2" fill="#fff" />
          <path d="M4 12.5c.6-2 2.1-3 4-3s3.4 1 4 3" fill="#fff" />
        </svg>
      );
  }
}

export function StatusBadge({ status }: { status: FieldStatus }) {
  return (
    <span className={`status status--${status}`}>
      <StatusIcon status={status} />
      {STATUS_LABELS[status]}
    </span>
  );
}
