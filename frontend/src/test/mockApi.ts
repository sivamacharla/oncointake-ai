import { vi } from "vitest";
import compare1001 from "./fixtures/compare_1001.json";
import config from "./fixtures/config.json";
import documents1001 from "./fixtures/documents_1001.json";
import evaluation from "./fixtures/evaluation.json";
import health from "./fixtures/health.json";
import intake1001 from "./fixtures/intake_1001.json";
import intake1004 from "./fixtures/intake_1004.json";
import patients from "./fixtures/patients.json";
import search1002 from "./fixtures/search_1002.json";
import summary1001 from "./fixtures/summary_1001.json";
import summaryFallback from "./fixtures/summary_1001_llm_fallback.json";

// Fixtures are real API responses exported by backend/scripts/export_frontend_fixtures.py.
export const fixtures = {
  compare1001,
  config,
  documents1001,
  evaluation,
  health,
  intake1001,
  intake1004,
  patients,
  search1002,
  summary1001,
  summaryFallback,
};

export type Route = (url: URL, init?: RequestInit) => { status?: number; body: unknown } | undefined;

export function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
}

export function errorBody(code: string, message: string, details: Record<string, unknown> = {}) {
  return { error: { code, message, details, request_id: "test-req" } };
}

/** Default routes answer like the seeded backend; extra routes are tried first. */
export function mockFetch(extra: Route[] = []) {
  const defaults: Route = (url) => {
    const p = url.pathname;
    if (p === "/api/health") return { body: fixtures.health };
    if (p === "/api/config") return { body: fixtures.config };
    if (p === "/api/patients") return { body: fixtures.patients };
    if (/^\/api\/patients\/[^/]+\/documents$/.test(p)) return { body: fixtures.documents1001 };
    if (p === "/api/patients/ONC-1004/intake") return { body: { ...fixtures.intake1004, strategy: url.searchParams.get("strategy") ?? "hybrid" } };
    if (/^\/api\/patients\/[^/]+\/intake$/.test(p)) return { body: { ...fixtures.intake1001, strategy: url.searchParams.get("strategy") ?? "hybrid" } };
    if (/^\/api\/patients\/[^/]+\/summary$/.test(p))
      return { body: url.searchParams.get("mode") === "llm" ? fixtures.summaryFallback : fixtures.summary1001 };
    if (p === "/api/retrieval/search") return { body: fixtures.search1002 };
    if (p === "/api/retrieval/compare") return { body: fixtures.compare1001 };
    if (p === "/api/evaluation/results") return { body: fixtures.evaluation };
    return { status: 404, body: errorBody("not_found", "Not Found") };
  };
  const fn = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = new URL(typeof input === "string" ? input : input instanceof URL ? input.href : input.url, "http://localhost");
    for (const route of [...extra, defaults]) {
      const r = route(url, init);
      if (r) return jsonResponse(r.body, r.status ?? 200);
    }
    throw new Error("unreachable");
  });
  vi.stubGlobal("fetch", fn);
  return fn;
}

export const calls = (fn: ReturnType<typeof mockFetch>) =>
  fn.mock.calls.map(([input, init]) => ({ url: String(input), method: (init as RequestInit | undefined)?.method ?? "GET", body: (init as RequestInit | undefined)?.body }));
