import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { niceTicks } from "../components/BarList";
import { EvaluationDashboard, deriveFindings } from "../components/EvaluationDashboard";
import { RetrievalDebugger } from "../components/RetrievalDebugger";
import { calls, errorBody, fixtures, mockFetch } from "../test/mockApi";
import type { EvaluationResults, PatientSummary } from "../types";

afterEach(() => vi.unstubAllGlobals());

const patients = fixtures.patients as PatientSummary[];
const evaluation = fixtures.evaluation as unknown as EvaluationResults;

describe("RetrievalDebugger", () => {
  it("runs a search and shows per-stage ranks, timings and the isolation counter", async () => {
    const fetchMock = mockFetch();
    render(<RetrievalDebugger patients={patients} patientId="ONC-1002" onPatientChange={vi.fn()} />);
    const query = screen.getByLabelText("Query");
    await userEvent.clear(query);
    await userEvent.type(query, "biomarker panel");
    await userEvent.selectOptions(screen.getByLabelText("Strategy"), "hybrid");
    await userEvent.click(screen.getByRole("button", { name: "Search" }));

    const results = await screen.findByRole("region", { name: "Search results" });
    const rows = within(results).getAllByRole("row").slice(1);
    expect(rows).toHaveLength(3);
    expect(rows[0]).toHaveTextContent("Laboratory Report");
    expect(rows[0]).toHaveTextContent("#1");
    expect(within(results).getAllByRole("columnheader").map((h) => h.textContent)).toEqual(["Rank", "Passage", "BM25", "Vector", "RRF"]);
    expect(within(results).getByText("blocked cross-patient: 0")).toBeInTheDocument();
    const body = JSON.parse(String(calls(fetchMock).find((c) => c.url === "/api/retrieval/search")!.body));
    expect(body).toEqual({ patient_id: "ONC-1002", query: "biomarker panel", strategy: "hybrid", top_k: 5 });

    await userEvent.click(within(results).getAllByRole("button", { name: "Show text" })[0]!);
    expect(within(results).getByText(/EGFR/)).toBeInTheDocument();
  });

  it("compares all four strategies side by side", async () => {
    mockFetch();
    render(<RetrievalDebugger patients={patients} patientId="ONC-1001" onPatientChange={vi.fn()} />);
    await userEvent.click(screen.getByRole("button", { name: "Compare all strategies" }));
    for (const s of ["bm25", "vector", "hybrid", "hybrid_rerank"]) expect(await screen.findByTestId(`compare-${s}`)).toBeInTheDocument();
    expect(within(screen.getByTestId("compare-hybrid_rerank")).getByText("Reranker unavailable: results use RRF order.")).toBeInTheDocument();
  });

  it("refuses an empty query without calling the API", async () => {
    const fetchMock = mockFetch();
    render(<RetrievalDebugger patients={patients} patientId="ONC-1001" onPatientChange={vi.fn()} />);
    await userEvent.clear(screen.getByLabelText("Query"));
    await userEvent.click(screen.getByRole("button", { name: "Search" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Enter a query.");
    expect(fetchMock).not.toHaveBeenCalled();
  });
});

describe("EvaluationDashboard", () => {
  it("renders measured numbers from the results file, with a table view", async () => {
    mockFetch();
    render(<EvaluationDashboard />);
    const section = (await screen.findByRole("heading", { name: "Retrieval metrics (table view)" })).closest("section")!;
    const mainTable = within(section).getAllByRole("table")[0]!; // the second table breaks MRR down by query type
    const row = within(mainTable).getByRole("row", { name: /Hybrid \+ rerank/ });
    const m = evaluation.retrieval.hybrid_rerank;
    expect(row).toHaveTextContent(m.ndcg_at_k.toFixed(3));
    expect(row).toHaveTextContent(m.mrr.toFixed(3));
    expect(screen.getByRole("figure", { name: "nDCG@5" })).toBeInTheDocument();
    expect(screen.getByRole("listitem", { name: `Hybrid + rerank: ${m.ndcg_at_k.toFixed(3)}` })).toBeInTheDocument();
  });

  it("derives its findings from the data instead of hardcoding a winner", () => {
    const flipped: EvaluationResults = structuredClone(evaluation);
    flipped.retrieval.bm25.ndcg_at_k = 0.99;
    expect(deriveFindings(flipped)[0]).toMatch(/^Highest nDCG@5: BM25 \(keyword\) \(0\.990\)/);
    const findings = deriveFindings(evaluation);
    expect(findings.some((f) => f.includes("ONC-1001 diagnosis expected documented, got missing"))).toBe(true);
    expect(findings.at(-1)).toMatch(/Missed: h01, h02, h03/);
  });

  it("offers to run an evaluation when no results exist, then shows them", async () => {
    let hasResults = false;
    mockFetch([
      (url, init) => {
        if (url.pathname === "/api/evaluation/results" && !hasResults) return { status: 404, body: errorBody("no_evaluation_results", "No results yet.") };
        if (url.pathname === "/api/evaluation/run" && init?.method === "POST") return { status: 202, body: { job_id: "abcdefabcdefabcd", status: "queued", stage: "queued", progress: 0, stages: [] } };
        if (url.pathname === "/api/jobs/abcdefabcdefabcd") {
          hasResults = true;
          return { body: { job_id: "abcdefabcdefabcd", status: "completed", stage: "completed", progress: 100, stages: [] } };
        }
        return undefined;
      },
    ]);
    render(<EvaluationDashboard />);
    expect(await screen.findByText(/No evaluation results yet/)).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Run evaluation" }));
    await waitFor(() => expect(screen.getByRole("heading", { name: "What the numbers say" })).toBeInTheDocument(), { timeout: 3000 });
  });
});

describe("niceTicks", () => {
  it("produces round, covering ticks", () => {
    expect(niceTicks(86.1)).toEqual({ max: 100, ticks: [0, 25, 50, 75, 100] });
    expect(niceTicks(0)).toEqual({ max: 1, ticks: [0, 1] });
  });
});

describe("labelledTicks", () => {
  it("labels the ends and an exact middle only", async () => {
    const { labelledTicks } = await import("../components/BarList");
    expect(labelledTicks([0, 0.25, 0.5, 0.75, 1])).toEqual([0, 0.5, 1]);
    expect(labelledTicks([0, 500, 1000, 1500])).toEqual([0, 1500]);
    expect(labelledTicks([0, 1])).toEqual([0, 1]);
  });
});
