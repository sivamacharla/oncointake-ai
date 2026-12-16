import { ApiError } from "../api";

export function errorText(error: unknown): { code: string; message: string; requestId: string | null } {
  if (error instanceof ApiError) return { code: error.code, message: error.message, requestId: error.requestId };
  if (error instanceof Error) return { code: "client_error", message: error.message, requestId: null };
  return { code: "client_error", message: String(error), requestId: null };
}

export function ErrorNotice({ error, onRetry }: { error: unknown; onRetry?: () => void }) {
  const { code, message, requestId } = errorText(error);
  return (
    <div className="alert alert--error" role="alert">
      <div className="alert__title">Something went wrong</div>
      <p className="small">
        {message} <code>{code}</code>
      </p>
      {requestId && <p className="tiny muted">Request ID: {requestId}</p>}
      {onRetry && (
        <div>
          <button type="button" className="btn btn--ghost btn--small" onClick={onRetry}>
            Try again
          </button>
        </div>
      )}
    </div>
  );
}
