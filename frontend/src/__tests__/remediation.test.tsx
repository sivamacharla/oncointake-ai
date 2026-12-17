// UI behaviour added after the independent QA review (see qa/REMEDIATION.md).
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError, api, waitForJob } from "../api";
import { FieldCard } from "../components/FieldCard";
import { RetrievalDebugger } from "../components/RetrievalDebugger";
import { fixtures, jsonResponse, mockFetch } from "../test/mockApi";
import type { IntakeField, PatientSummary, RetrievalResult } from "../types";

afterEach(() => {
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

const patients = fixtures.patients as PatientSummary[];
const search = fixtures.search1002 as unknown as RetrievalResult;

describe("api client hardening", () => {
  it("rejects a successful response that is not JSON", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response("<html>login page</html>", { status: 200 })));
    const err = (await api.patients().catch((e: unknown) => e)) as ApiError;
    expect(err).toBeInstanceOf(ApiError);
    expect(err.code).toBe("invalid_response");
  });

  it("times out a request that never answers", async () => {
    vi.useFakeTimers();
    vi.stubGlobal(
      "fetch",
      vi.fn(
        (_url: string, init?: RequestInit) =>
          new Promise((_resolve, reject) => init?.signal?.addEventListener("abort", () => reject(new DOMException("aborted", "AbortError")))),
      ),
    );
    const pending = api.health().catch((e: unknown) => e);
    await vi.advanceTimersByTimeAsync(90_001);
    expect(((await pending) as ApiError).code).toBe("timeout");
  });

  it("stops polling a job that never finishes", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => jsonResponse({ job_id: "a", status: "running", stage: "x", progress: 10, stages: [] })));
    const err = (await waitForJob("a", () => undefined, 1, undefined, 5).catch((e: unknown) => e)) as ApiError;
    expect(err.code).toBe("job_timeout");
  });
});

describe("retrieval no-answer and stale responses", () => {
  it("explains a no-answer result instead of showing unrelated passages", async () => {
    mockFetch([
      (url) =>
        url.pathname === "/api/retrieval/search"
          ? { body: { ...search, hits: [], no_answer: true, warnings: ["No passage in this patient's records met the relevance threshold for this query."] } }
          : undefined,
    ]);
    render(<RetrievalDebugger patients={patients} patientId="ONC-1002" onPatientChange={vi.fn()} />);
    await userEvent.click(screen.getByRole("button", { name: "Search" }));
    expect(await screen.findByText(/No answer: nothing in this patient's records was relevant enough/)).toBeInTheDocument();
  });

  it("drops a search response that arrives after the patient was switched", async () => {
    let release: (r: Response) => void = () => undefined;
    vi.stubGlobal(
      "fetch",
      vi.fn(() => new Promise<Response>((resolve) => (release = resolve))),
    );
    const { rerender } = render(<RetrievalDebugger patients={patients} patientId="ONC-1002" onPatientChange={vi.fn()} />);
    await userEvent.click(screen.getByRole("button", { name: "Search" }));
    rerender(<RetrievalDebugger patients={patients} patientId="ONC-1001" onPatientChange={vi.fn()} />);
    release(jsonResponse(search)); // ONC-1002's answer, now stale
    await waitFor(() => expect(screen.getByRole("button", { name: "Search" })).toBeEnabled());
    expect(screen.queryByRole("region", { name: "Search results" })).not.toBeInTheDocument();
  });

  it("shows merged duplicate passages with all their pages", async () => {
    const hit = { ...search.hits[0]!, pages: [1, 2], duplicate_chunk_ids: ["dup#c1"] };
    mockFetch([(url) => (url.pathname === "/api/retrieval/search" ? { body: { ...search, hits: [hit] } } : undefined)]);
    render(<RetrievalDebugger patients={patients} patientId="ONC-1002" onPatientChange={vi.fn()} />);
    await userEvent.click(screen.getByRole("button", { name: "Search" }));
    const results = await screen.findByRole("region", { name: "Search results" });
    expect(within(results).getByText(/pages 1, 2/)).toBeInTheDocument();
    expect(within(results).getByText(/2 identical passages merged/)).toBeInTheDocument();
  });
});

describe("gap labels", () => {
  it("separates pending results from results the records list as not available", () => {
    const base = (fixtures.intake1001 as unknown as { fields: IntakeField[] }).fields.find((f) => f.field === "biomarkers")!;
    const field: IntakeField = {
      ...base,
      status: "pending",
      record_status: "pending",
      values: [],
      pending_items: [
        { value: "ALK: pending", normalized: "alk: pending", citations: [], gap: "pending" },
        { value: "PD-L1: not available", normalized: "pd-l1: not available", citations: [], gap: "unavailable" },
      ],
    };
    render(<FieldCard field={field} onSaveCorrection={vi.fn()} onClearCorrection={vi.fn()} />);
    expect(within(screen.getByRole("list", { name: "Biomarker report pending" })).getByText("ALK: pending")).toBeInTheDocument();
    expect(within(screen.getByRole("list", { name: "Biomarker report not available" })).getByText("PD-L1: not available")).toBeInTheDocument();
  });
});
