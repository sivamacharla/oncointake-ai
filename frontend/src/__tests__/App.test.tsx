import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import App from "../App";
import { mockFetch } from "../test/mockApi";

afterEach(() => vi.unstubAllGlobals());

describe("App", () => {
  it("identifies itself as an independent synthetic-data demo", async () => {
    mockFetch();
    render(<App />);
    const note = screen.getByRole("note");
    expect(note).toHaveTextContent("Independent demo.");
    expect(note).toHaveTextContent("synthetic");
    expect(note).toHaveTextContent("not medical advice");
    expect(note).toHaveTextContent("no HIPAA compliance claim");
    expect(await screen.findByText(/API healthy/)).toBeInTheDocument();
  });

  it("lists patients, switches patient and moves between tabs", async () => {
    mockFetch();
    render(<App />);
    const list = await screen.findByRole("heading", { name: "Patients" });
    const buttons = within(list.closest("section")!).getAllByRole("button");
    expect(buttons).toHaveLength(6);
    expect(buttons[0]).toHaveAttribute("aria-current", "true");

    await userEvent.click(screen.getByRole("button", { name: /ONC-1004/ }));
    expect(await screen.findByRole("heading", { name: /ONC-1004 · Ovarian/ })).toBeInTheDocument();

    await userEvent.click(screen.getByRole("tab", { name: "Retrieval debugger" }));
    expect(screen.getByRole("tab", { name: "Retrieval debugger" })).toHaveAttribute("aria-selected", "true");
    expect(screen.getByLabelText("Patient")).toHaveValue("ONC-1004");

    await userEvent.click(screen.getByRole("tab", { name: "Evaluation" }));
    expect(await screen.findByRole("heading", { name: "What the numbers say" })).toBeInTheDocument();
  });

  it("opens the tab named in the URL hash and keeps the hash in sync", async () => {
    mockFetch();
    window.history.replaceState(null, "", "#evaluation");
    render(<App />);
    expect(await screen.findByRole("heading", { name: "What the numbers say" })).toBeInTheDocument();
    await userEvent.click(screen.getByRole("tab", { name: "Patient intake" }));
    expect(window.location.hash).toBe("#intake");
    window.history.replaceState(null, "", "#");
  });

  it("shows a retryable error when the API is down", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => Promise.reject(new TypeError("Failed to fetch"))));
    render(<App />);
    expect(await screen.findByRole("alert")).toHaveTextContent("Cannot reach the OncoIntake API");
    mockFetch();
    await userEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(await screen.findByRole("heading", { name: "Patients" })).toBeInTheDocument();
  });
});
