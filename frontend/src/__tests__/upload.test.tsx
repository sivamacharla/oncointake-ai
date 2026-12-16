import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError, api } from "../api";
import { UploadPanel, precheck } from "../components/UploadPanel";
import type { Job } from "../types";

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

const file = (name: string, content = "BIOMARKER RESULTS:\nHER2: Negative", type = "text/plain") => new File([content], name, { type });

function job(partial: Partial<Job>): Job {
  return { job_id: "0123456789abcdef", kind: "ingest", patient_id: "ONC-1001", filename: "r.txt", status: "running", stage: "extracting", progress: 10, stages: [], result: null, error: null, ...partial };
}

describe("precheck", () => {
  it("rejects unsupported, empty and oversized files before uploading", () => {
    expect(precheck(file("scan.docx"), 1000)).toMatch(/Unsupported file type/);
    expect(precheck(file("empty.txt", ""), 1000)).toBe("The file is empty.");
    expect(precheck(file("big.txt", "x".repeat(2000)), 1000)).toMatch(/limit/);
    expect(precheck(file("REPORT.PDF"), 1000)).toBeNull();
  });
});

describe("UploadPanel", () => {
  it("shows each processing stage and the updated intake on success", async () => {
    vi.spyOn(api, "upload").mockImplementation(async (_p, _f, onProgress) => {
      onProgress?.(0.5);
      onProgress?.(1);
      return job({ status: "queued", stage: "queued", progress: 0 });
    });
    const stages = [
      job({ stage: "embedding", progress: 55, stages: [{ stage: "extracting", ms: 0.4 }, { stage: "chunking", ms: 0.2 }] }),
      job({
        status: "completed",
        stage: "completed",
        progress: 100,
        stages: ["extracting", "chunking", "embedding", "indexing", "refreshing_intake"].map((s) => ({ stage: s, ms: 1 })),
        result: {
          ingest: { chunks: 2, flagged_chunks: 0, warnings: [], document: { doc_id: "ONC-1001/r.txt", document_type: "biomarker_report" } },
          intake_status: { biomarkers: "documented" },
        },
      }),
    ];
    vi.spyOn(api, "job").mockImplementation(async () => stages.shift()!);
    const onIngested = vi.fn();
    render(<UploadPanel patientId="ONC-1001" maxBytes={5_000_000} onIngested={onIngested} />);

    await userEvent.upload(screen.getByLabelText("Upload a record for ONC-1001"), file("r.txt"));

    expect(await screen.findByText("Added ONC-1001/r.txt", {}, { timeout: 3000 })).toBeInTheDocument();
    expect(screen.getByText(/Biomarker report · 2 chunks/)).toBeInTheDocument();
    expect(screen.getByText(/Biomarkers documented/)).toBeInTheDocument();
    const steps = screen.getAllByRole("listitem").filter((li) => li.hasAttribute("data-state"));
    expect(steps.map((s) => s.getAttribute("data-state"))).toEqual(["done", "done", "done", "done", "done", "done"]);
    expect(screen.getByRole("progressbar")).toHaveAttribute("aria-valuenow", "100");
    expect(onIngested).toHaveBeenCalledTimes(1);
  });

  it("explains a rejected duplicate and marks the failed stage", async () => {
    vi.spyOn(api, "upload").mockResolvedValue(job({ status: "queued", stage: "queued", progress: 0 }));
    vi.spyOn(api, "job").mockResolvedValue(
      job({
        status: "failed",
        stage: "failed",
        stages: [{ stage: "extracting", ms: 0.3 }],
        error: { code: "duplicate_document", message: "This record is already on file.", details: { duplicate_of: "ONC-1001/old.txt" } },
      }),
    );
    const onIngested = vi.fn();
    render(<UploadPanel patientId="ONC-1001" maxBytes={5_000_000} onIngested={onIngested} />);
    await userEvent.upload(screen.getByLabelText("Upload a record for ONC-1001"), file("again.txt"));

    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("This record is already on file.");
    expect(alert).toHaveTextContent("duplicate_document");
    expect(alert).toHaveTextContent("Already stored as ONC-1001/old.txt");
    expect(screen.getByText("Extract text").closest("li")).toHaveAttribute("data-state", "failed");
    expect(onIngested).not.toHaveBeenCalled();
  });

  it("shows a synchronous rejection from the server", async () => {
    vi.spyOn(api, "upload").mockRejectedValue(new ApiError(415, "unsupported_type", "Only PDF, TXT and JSON files are supported."));
    render(<UploadPanel patientId="ONC-1001" maxBytes={5_000_000} onIngested={vi.fn()} />);
    await userEvent.upload(screen.getByLabelText("Upload a record for ONC-1001"), file("x.txt"));
    expect(await screen.findByRole("alert")).toHaveTextContent("unsupported_type");
  });

  it("never sends a file that fails the client-side checks", async () => {
    const upload = vi.spyOn(api, "upload");
    render(<UploadPanel patientId="ONC-1001" maxBytes={10} onIngested={vi.fn()} />);
    await userEvent.upload(screen.getByLabelText("Upload a record for ONC-1001"), file("long.txt", "more than ten bytes"));
    await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent("rejected_before_upload"));
    expect(upload).not.toHaveBeenCalled();
  });
});
