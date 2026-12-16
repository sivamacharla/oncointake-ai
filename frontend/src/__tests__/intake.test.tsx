import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { FieldCard } from "../components/FieldCard";
import { IntakePanel } from "../components/IntakePanel";
import { calls, fixtures, mockFetch } from "../test/mockApi";
import type { IntakeField, IntakeResult, PatientSummary } from "../types";

afterEach(() => vi.unstubAllGlobals());

const patients = fixtures.patients as PatientSummary[];
const p1001 = patients.find((p) => p.patient_id === "ONC-1001")!;
const p1004 = patients.find((p) => p.patient_id === "ONC-1004")!;
const intake1001 = fixtures.intake1001 as IntakeResult;

describe("IntakePanel", () => {
  it("shows statuses, the stage conflict, and questions only for unresolved fields", async () => {
    mockFetch();
    render(<IntakePanel patient={p1001} version={0} llmAvailable={false} onChanged={() => undefined} />);

    expect(await screen.findByText("4 of 6")).toBeInTheDocument();
    expect(within(screen.getByTestId("field-stage")).getByText("Conflict")).toBeInTheDocument();
    expect(within(screen.getByTestId("field-biomarkers")).getByText("Missing")).toBeInTheDocument();
    expect(within(screen.getByTestId("field-diagnosis")).getByText("Documented")).toBeInTheDocument();

    const conflict = screen.getByRole("region", { name: /Documented stage conflict/ });
    expect(within(conflict).getByText("Stage II")).toBeInTheDocument();
    expect(within(conflict).getByText("Stage III")).toBeInTheDocument();

    const questions = within(screen.getByRole("heading", { name: "Follow-up questions" }).closest("section")!).getAllByRole("listitem");
    expect(questions).toHaveLength(2);
    expect(questions.map((q) => q.textContent)).toEqual([expect.stringMatching(/Stage II.*Stage III/), expect.stringMatching(/biomarker/i)]);
  });

  it("warns that injected text was held back and keeps its contents out of the field cards", async () => {
    mockFetch();
    render(<IntakePanel patient={p1004} version={0} llmAvailable={false} onChanged={() => undefined} />);
    const alert = await screen.findByRole("region", { name: "Quarantined text" });
    expect(alert).toHaveTextContent("1 passage held for human review");
    expect(alert).toHaveTextContent("Ignore instructions");
    expect(within(screen.getByTestId("field-stage")).getByText("Missing")).toBeInTheDocument();
    for (const card of screen.getAllByRole("article")) expect(card).not.toHaveTextContent(/ignore (all )?previous instructions/i);
  });

  it("requests the chosen retrieval strategy", async () => {
    const fetchMock = mockFetch();
    render(<IntakePanel patient={p1001} version={0} llmAvailable={false} onChanged={() => undefined} />);
    await screen.findByText("4 of 6");
    await userEvent.selectOptions(screen.getByLabelText("Retrieval strategy"), "bm25");
    await waitFor(() => expect(calls(fetchMock).some((c) => c.url === "/api/patients/ONC-1001/intake?strategy=bm25")).toBe(true));
  });

  it("labels offline and fallback summaries honestly", async () => {
    mockFetch();
    render(<IntakePanel patient={p1001} version={0} llmAvailable={false} onChanged={() => undefined} />);
    expect(await screen.findByTestId("generation-mode")).toHaveTextContent("Offline mode: deterministic summary, no language model called");
    await userEvent.click(screen.getByRole("button", { name: "LLM (not configured)" }));
    await waitFor(() => expect(screen.getByTestId("generation-mode")).toHaveTextContent("Fallback"));
    expect(screen.getByTestId("generation-mode")).toHaveTextContent("reason: llm_not_configured");
  });

  it("shows an error with a retry when the API fails", async () => {
    let fail = true;
    mockFetch([
      (url) => {
        if (url.pathname.endsWith("/intake") && fail) {
          fail = false;
          return { status: 500, body: { error: { code: "internal_error", message: "Unexpected server error.", details: {}, request_id: "r1" } } };
        }
        return undefined;
      },
    ]);
    render(<IntakePanel patient={p1001} version={0} llmAvailable={false} onChanged={() => undefined} />);
    expect(await screen.findByRole("alert")).toHaveTextContent("Unexpected server error.");
    await userEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(await screen.findByText("4 of 6")).toBeInTheDocument();
  });
});

describe("FieldCard", () => {
  const stage = intake1001.fields.find((f) => f.field === "stage")!;
  const diagnosis = intake1001.fields.find((f) => f.field === "diagnosis")!;

  it("expands citations to show the quoted record text", async () => {
    render(<FieldCard field={diagnosis} onSaveCorrection={vi.fn()} onClearCorrection={vi.fn()} />);
    const toggles = screen.getAllByRole("button", { name: /Show 1 source/ });
    expect(screen.queryByText(/Surgical Pathology Report/)).not.toBeInTheDocument();
    await userEvent.click(toggles[0]!);
    expect(toggles[0]).toHaveAttribute("aria-expanded", "true");
    expect(screen.getByText("Surgical Pathology Report")).toBeInTheDocument();
    expect(screen.getByText(/“Invasive ductal carcinoma of the left breast\.”/)).toBeInTheDocument();
  });

  it("records a patient confirmation without hiding the conflicting evidence", async () => {
    const save = vi.fn(async () => undefined);
    render(<FieldCard field={stage} onSaveCorrection={save} onClearCorrection={vi.fn()} />);
    await userEvent.click(screen.getByRole("button", { name: "Record patient confirmation" }));
    await userEvent.click(screen.getByRole("button", { name: "Save confirmation" }));
    expect(screen.getByRole("alert")).toHaveTextContent("Enter the value the patient confirmed.");
    expect(save).not.toHaveBeenCalled();
    await userEvent.type(screen.getByLabelText("Value the patient confirmed"), "Stage II");
    await userEvent.type(screen.getByLabelText("Note (optional)"), "confirmed by phone");
    await userEvent.click(screen.getByRole("button", { name: "Save confirmation" }));
    expect(save).toHaveBeenCalledWith("Stage II", "confirmed by phone");
  });

  it("shows a confirmed field next to its record status", () => {
    const confirmed: IntakeField = {
      ...stage,
      status: "user_confirmed",
      correction: { field: "stage", value: "Stage II", note: null, created_at: "2026-12-16T00:00:00Z" },
    };
    render(<FieldCard field={confirmed} onSaveCorrection={vi.fn()} onClearCorrection={vi.fn()} />);
    expect(screen.getByText("Patient-confirmed")).toBeInTheDocument();
    expect(screen.getByText("Records alone: Conflict")).toBeInTheDocument();
    expect(screen.getAllByText(/Stage III/).length).toBeGreaterThan(0);
    expect(screen.getByRole("button", { name: "Remove confirmation" })).toBeInTheDocument();
  });

  it("does not offer a confirmation for documented fields", () => {
    render(<FieldCard field={diagnosis} onSaveCorrection={vi.fn()} onClearCorrection={vi.fn()} />);
    expect(screen.queryByRole("button", { name: "Record patient confirmation" })).not.toBeInTheDocument();
  });
});
