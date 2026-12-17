import { QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";
import App from "../src/App.tsx";
import { ErrorBoundary } from "../src/app/ErrorBoundary";
import { MonitoringAuthProvider } from "../src/app/MonitoringAuthContext";
import { queryClient } from "../src/app/queryClient";
import { resetMonitoringKeyForTests } from "../src/services/apiClient";

function jsonResponse(body: unknown, status = 200) {
  return { ok: status >= 200 && status < 300, status, json: async () => body };
}

function renderApp(path = "/") {
  queryClient.clear();
  resetMonitoringKeyForTests();
  return render(<QueryClientProvider client={queryClient}><MonitoringAuthProvider><MemoryRouter initialEntries={[path]} future={{ v7_startTransition: true, v7_relativeSplatPath: true }}><ErrorBoundary><App /></ErrorBoundary></MemoryRouter></MonitoringAuthProvider></QueryClientProvider>);
}

function emptySummary() {
  return {
    counter_scope: "process_local", started_at: "2026-12-15T00:00:00Z", uptime_seconds: 10,
    total_requests: 0, successful_requests: 0, failed_requests: 0, error_rate: 0,
    requests_by_status: {}, errors_by_type: {}, errors_by_endpoint: {}, average_latency_ms: null,
    p50_latency_ms: null, p95_latency_ms: null, p99_latency_ms: null, latency_window_seconds: 900,
    latency_observations: 0, model_load_status: "not_loaded", model_loads_total: 0,
    model_load_failures: 0, model_load_duration_ms: null, active_model: null,
    storage_available: true, storage_status: "available", persistence_dropped_events: 0,
    storage_errors: 0, pending_persistence_events: 0, models: [],
  };
}

function successfulDashboardFetch() {
  return vi.fn().mockImplementation(async (input: RequestInfo | URL) => {
    const path = String(input);
    if (path.includes("/models")) return jsonResponse({ since_minutes: 1440, limit: 100, active_model_name: null, active_model_version: null, active_model_scope: "process_local", aggregation_scope: "shared_sqlite_best_effort", storage_status: "available", items: [] });
    if (path.includes("/predictions")) return jsonResponse({ since_minutes: 1440, limit: 100, storage_status: "available", aggregation_scope: "shared_sqlite_best_effort", items: [], timeline: [] });
    return jsonResponse(emptySummary());
  });
}

describe("ACSS dashboard", () => {
  it("renders the application and accessible navigation", async () => {
    vi.stubGlobal("fetch", successfulDashboardFetch());
    renderApp();
    expect(screen.getByRole("navigation", { name: "Main navigation" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Good to see you" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: /Classify ticket/ })).toBeInTheDocument();
  });

  it("navigates to classification from the sidebar", async () => {
    vi.stubGlobal("fetch", successfulDashboardFetch());
    renderApp();
    await userEvent.click(screen.getByRole("link", { name: "Classify ticket" }));
    expect(screen.getByRole("heading", { name: "Classify a ticket" })).toBeInTheDocument();
  });

  it("lists a development incident and preserves a human confirmation action", async () => {
    const incident = {
      id: "synthetic-incident", lane: "INTERNAL_IT", service_key: "UNSPECIFIED", service_provenance: "UNKNOWN", status: "SUSPECTED", severity: "LOW",
      first_observed_at: "2026-12-17T10:00:00Z", last_observed_at: "2026-12-17T10:05:00Z", related_ticket_count: 3,
      ai_recommendation: { human_confirmation_required: true }, human_decision: null, version: 1, ticket_ids: [], ticket_suggestions: [],
    };
    const fetchMock = vi.fn().mockImplementation(async (input: RequestInfo | URL) => {
      const path = String(input);
      if (path.includes("/api/v1/incidents/worker/status")) return jsonResponse({
        availability: "AVAILABLE", status: "AVAILABLE", updated_at: "2026-12-17T10:05:00Z",
        last_successful_cycle_at: "2026-12-17T10:05:00Z", heartbeat_age_seconds: 2, stale_after_seconds: 90,
        processing_lag_seconds: 15, cycle_duration_ms: 20, processed_events: 4,
        consecutive_failures: 0, isolation_forest_state: "UNAVAILABLE", diagnostic_code: null,
      });
      if (path.includes("/api/v1/incidents/alerts")) return jsonResponse([]);
      if (path.endsWith("/review")) return jsonResponse({ ...incident, status: "CONFIRMED", version: 2, human_decision: [{ decision: "CONFIRMED" }] });
      if (path.includes("/api/v1/incidents")) return jsonResponse({ items: [incident], total: 1 });
      return jsonResponse(emptySummary());
    });
    vi.stubGlobal("fetch", fetchMock);
    renderApp("/incidents");
    expect(await screen.findByText("UNSPECIFIED")).toBeInTheDocument();
    expect(await screen.findByText(/AVAILABLE · last cycle/)).toBeInTheDocument();
    await userEvent.type(screen.getByLabelText("Reviewer reference"), "synthetic-reviewer");
    await userEvent.click(screen.getByRole("button", { name: "Confirm" }));
    await waitFor(() => expect(fetchMock).toHaveBeenCalledWith(
      "/api/v1/incidents/synthetic-incident/review",
      expect.objectContaining({ method: "PATCH", body: expect.stringContaining('"decision":"CONFIRM"') }),
    ));
  });

  it("shows dashboard loading feedback while monitoring requests are pending", () => {
    vi.stubGlobal("fetch", vi.fn(() => new Promise(() => undefined)));
    renderApp();
    expect(screen.getByRole("status", { name: "Loading data" })).toBeInTheDocument();
  });

  it("shows honest empty states when monitoring has no observations", async () => {
    vi.stubGlobal("fetch", vi.fn().mockImplementation(async (input: RequestInfo | URL) => {
      const path = String(input);
      if (path.includes("/models")) return jsonResponse({ items: [], active_model_name: null, active_model_version: null });
      if (path.includes("/predictions")) return jsonResponse({ items: [], timeline: [] });
      return jsonResponse(emptySummary());
    }));
    renderApp();
    expect(await screen.findByText("No prediction activity yet")).toBeInTheDocument();
    expect(screen.getByText("No class aggregates yet")).toBeInTheDocument();
    expect(screen.queryByText(/confidence average/i)).not.toBeInTheDocument();
  });

  it("identifies the development dummy without presenting it as production-approved", async () => {
    vi.stubGlobal("fetch", vi.fn().mockImplementation(async (input: RequestInfo | URL) => {
      const path = String(input);
      if (path.includes("/models")) return jsonResponse({ items: [{ model_name: "acss-synthetic-dummy", model_version: "0.0.0-dummy", active: true, development_only: true, model_load_status: "unknown", model_load_count: 0, model_load_failures: 0, model_load_duration_ms: null, prediction_count: 3, prediction_errors: 0, prediction_error_rate: 0, average_prediction_latency_ms: null, p50_prediction_latency_ms: null, p95_prediction_latency_ms: null, p99_prediction_latency_ms: null, class_counts: { Incident: 3, Request: 0, Problem: 0, Change: 0 }, class_proportions: { Incident: 1, Request: 0, Problem: 0, Change: 0 } }] });
      if (path.includes("/predictions")) return jsonResponse({ items: [], timeline: [] });
      return jsonResponse({ ...emptySummary(), active_model: { model_name: "acss-synthetic-dummy", model_version: "0.0.0-dummy", development_only: true } });
    }));
    renderApp();
    expect(await screen.findByText("Development placeholder loaded")).toBeInTheDocument();
    expect(screen.getByText("Development-only; not a validated production model.")).toBeInTheDocument();
    expect(screen.queryByText("Production model available")).not.toBeInTheDocument();
  });
});

describe("knowledge base dashboard", () => {
  it("shows the knowledge navigation and an honest empty state", async () => {
    vi.stubGlobal("fetch", vi.fn().mockImplementation(async (input: RequestInfo | URL) => {
      if (String(input).includes("/api/v1/knowledge/documents")) return jsonResponse({ items: [], page: 1, page_size: 100, total: 0 });
      return jsonResponse(emptySummary());
    }));
    renderApp("/knowledge");
    expect(await screen.findByRole("heading", { name: "Knowledge base" })).toBeInTheDocument();
    expect(await screen.findByText("No knowledge documents have been registered.")).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Knowledge base" })).toBeInTheDocument();
  });
});

describe("classification workflow", () => {
  it("submits the actual text request and displays the API response", async () => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse({ label: "Request", confidence: 0.875, model_name: "acss-synthetic-dummy", model_version: "0.0.0-dummy" }));
    vi.stubGlobal("fetch", fetchMock);
    renderApp("/classification");
    await userEvent.type(screen.getByLabelText("Ticket text"), "Please request account access");
    await userEvent.click(screen.getByRole("button", { name: "Classify ticket" }));
    expect(await screen.findByText("CLASSIFICATION COMPLETE")).toBeInTheDocument();
    expect(screen.getByText("Request")).toBeInTheDocument();
    expect(screen.getByText("87.5%")).toBeInTheDocument();
    const [url, options] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(url).toContain("/api/v1/ai/classify");
    expect(options.method).toBe("POST");
    expect(JSON.parse(String(options.body))).toEqual({ text: "Please request account access" });
  });

  it("rejects empty text in the browser without sending a request", async () => {
    const fetchMock = vi.fn();
    vi.stubGlobal("fetch", fetchMock);
    renderApp("/classification");
    await userEvent.click(screen.getByRole("button", { name: "Classify ticket" }));
    expect(screen.getByRole("alert")).toHaveTextContent("Enter ticket text");
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("shows a safe API error and allows retry", async () => {
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(jsonResponse({ detail: "Classifier is unavailable" }, 503))
      .mockResolvedValueOnce(jsonResponse({ label: "Problem", confidence: 0.61, model_name: "demo", model_version: "1" }));
    vi.stubGlobal("fetch", fetchMock);
    renderApp("/classification");
    await userEvent.type(screen.getByLabelText("Ticket text"), "Synthetic request content");
    await userEvent.click(screen.getByRole("button", { name: "Classify ticket" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Classification is currently unavailable");
    await userEvent.click(screen.getByRole("button", { name: "Classify ticket" }));
    expect(await screen.findByText("Problem")).toBeInTheDocument();
  });

  it("cancels an in-flight classification without showing a network failure", async () => {
    vi.stubGlobal("fetch", vi.fn((_input: RequestInfo | URL, options?: RequestInit) => new Promise((_resolve, reject) => {
      options?.signal?.addEventListener("abort", () => reject(new DOMException("Aborted", "AbortError")), { once: true });
    })));
    renderApp("/classification");
    await userEvent.type(screen.getByLabelText("Ticket text"), "Synthetic cancellable request");
    await userEvent.click(screen.getByRole("button", { name: "Classify ticket" }));
    await userEvent.click(await screen.findByRole("button", { name: "Cancel request" }));
    expect(await screen.findByRole("status")).toHaveTextContent("Request cancelled");
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
  });
});

describe("dual-lane ticket workflow", () => {
  it("creates an external ticket and displays partial triage results", async () => {
    const ticket = {
      id: "ticket-fixture-1", lane: "EXTERNAL_CUSTOMER", language_code: "en", requester_ref: null,
      subject: "Duplicate payment", description: "Synthetic subscription was charged twice",
      status: "OPEN", approved_category: null, approved_priority: null, assigned_team: null,
      assigned_agent_ref: null, approved_sentiment: null, resolution: null, affected_users: null,
      version: 1, created_at: "2026-12-16T10:00:00Z", updated_at: "2026-12-16T10:00:00Z",
    };
    const triage = {
      id: "triage-fixture-1", ticket_id: ticket.id, created_at: ticket.created_at, duration_ms: 1,
      requires_manual_review: true,
      category: { status: "UNAVAILABLE", value: null, confidence: null, model_name: null, model_version: null, reason: "No validated model" },
      priority: { status: "UNCERTAIN", value: "MEDIUM", policy_name: "dev-policy", policy_version: "0.1.0-dev", evidence: [], reason: "Agent review" },
      routing: { status: "UNCERTAIN", team: "CUSTOMER_BILLING", policy_name: "dev-routing", policy_version: "0.1.0-dev", reason: "Agent review", manual_review: true },
      sentiment: { status: "UNAVAILABLE", value: "UNKNOWN", confidence: null, provider: "unavailable", provider_version: null, supported_languages: [], reason: "No validated provider" },
    };
    const fetchMock = vi.fn().mockImplementation(async (input: RequestInfo | URL) => {
      const path = String(input);
      if (path.includes("/triage")) return jsonResponse(triage);
      if (path.endsWith("/tickets") && !path.includes("?")) return jsonResponse(ticket, 201);
      if (path.includes("/tickets")) return jsonResponse({ items: [ticket], page: 1, page_size: 50, total: 1 });
      return jsonResponse({});
    });
    vi.stubGlobal("fetch", fetchMock);
    renderApp("/tickets");
    await userEvent.selectOptions(screen.getByLabelText("Support lane"), "EXTERNAL_CUSTOMER");
    await userEvent.selectOptions(screen.getByLabelText("Ticket language (optional)"), "en");
    await userEvent.type(screen.getByLabelText("Subject"), "Duplicate payment");
    await userEvent.type(screen.getByLabelText("Description"), "Synthetic subscription was charged twice");
    await userEvent.click(screen.getByRole("button", { name: "Create ticket" }));
    expect(await screen.findByRole("heading", { name: "Ticket queue" })).toBeInTheDocument();
    await userEvent.click(await screen.findByRole("button", { name: "Run triage" }));
    expect(await screen.findByText("Agent review required")).toBeInTheDocument();
    expect(screen.getByText("Routing: CUSTOMER_BILLING")).toBeInTheDocument();
    expect(fetchMock.mock.calls.some(([url]) => String(url).includes("/api/v1/tickets"))).toBe(true);
  });
});

describe("monitoring, health and navigation", () => {
  it("surfaces monitoring authentication errors and sends only the in-memory key header", async () => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse({ detail: "Monitoring authentication required" }, 401));
    vi.stubGlobal("fetch", fetchMock);
    renderApp("/settings");
    await userEvent.type(screen.getByLabelText("Monitoring API key"), "temporary-session-key");
    await userEvent.click(screen.getByRole("button", { name: "Apply for session" }));
    await userEvent.click(screen.getByRole("link", { name: "Monitoring" }));
    expect(await screen.findByText("Monitoring access required")).toBeInTheDocument();
    await waitFor(() => expect(fetchMock).toHaveBeenCalled());
    for (const [, options] of fetchMock.mock.calls as [string, RequestInit][]) {
      expect(new Headers(options.headers).get("X-ACSS-Monitoring-Key")).toBe("temporary-session-key");
    }
  });

  it("distinguishes API liveness from readiness and model/storage status", async () => {
    vi.stubGlobal("fetch", vi.fn().mockImplementation(async (input: RequestInfo | URL) => {
      const path = String(input);
      if (path.endsWith("/health/live")) return jsonResponse({ status: "live" });
      if (path.endsWith("/ready")) return jsonResponse({ detail: "Classifier is not ready" }, 503);
      if (path.endsWith("/monitoring/health")) return jsonResponse({ status: "degraded", storage_status: "degraded", storage_available: false, pending_persistence_events: 0, persistence_dropped_events: 0, model_load_status: "failed", classifier_ready: false, counter_scope: "process_local" });
      return jsonResponse({});
    }));
    renderApp("/system");
    expect(await screen.findByText("live")).toBeInTheDocument();
    expect(await screen.findAllByText("not ready")).toHaveLength(2);
    expect(screen.getByText("failed")).toBeInTheDocument();
    expect(screen.getByText("degraded")).toBeInTheDocument();
  });

  it("opens and closes responsive navigation with accessible controls", async () => {
    vi.stubGlobal("fetch", successfulDashboardFetch());
    renderApp();
    await userEvent.click(screen.getByRole("button", { name: "Open navigation" }));
    expect(screen.getAllByRole("button", { name: "Close navigation" })).toHaveLength(2);
    const navigation = within(screen.getByRole("navigation", { name: "Main navigation" }));
    await userEvent.click(navigation.getByRole("link", { name: "System health" }));
    expect(screen.getByRole("heading", { name: "System health" })).toBeInTheDocument();
  });

  it("documents prediction history as unavailable rather than creating sample records", () => {
    vi.stubGlobal("fetch", vi.fn());
    renderApp("/predictions");
    expect(screen.getByText("History endpoint not implemented")).toBeInTheDocument();
    expect(screen.getByText(/does not show fabricated records/i)).toBeInTheDocument();
    expect(screen.getByRole("navigation")).toBeInTheDocument();
  });
});

describe("typed API client", () => {
  it("normalizes API errors and keeps classification requests typed and minimal", async () => {
    const fetchMock = vi.fn().mockResolvedValue(jsonResponse({ detail: "Invalid classification request" }, 422));
    vi.stubGlobal("fetch", fetchMock);
    const { apiClient, ApiError } = await import("../src/services/apiClient");
    await expect(apiClient.classify({ text: "synthetic" })).rejects.toMatchObject({ name: "ApiError", status: 422, message: "The ACSS API rejected the request" });
    expect(fetchMock).toHaveBeenCalledWith("/api/v1/ai/classify", expect.objectContaining({ credentials: "omit", method: "POST" }));
    expect(ApiError).toBeDefined();
  });

  it("rejects malformed classification JSON and does not trust response fields", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(jsonResponse({ label: "Incident", confidence: 2, model_name: "demo", model_version: "1" })));
    const { apiClient } = await import("../src/services/apiClient");
    await expect(apiClient.classify({ text: "synthetic" })).rejects.toMatchObject({ status: 502, message: "The API returned an invalid classification response" });
  });

  it("surfaces malformed monitoring JSON as an API response error", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(jsonResponse({})));
    const { apiClient } = await import("../src/services/apiClient");
    await expect(apiClient.summary()).rejects.toMatchObject({ status: 502, message: "The API returned an invalid response" });
  });

  it("does not render an application exception payload", () => {
    const Broken = () => { throw new Error("private synthetic ticket marker"); };
    const consoleError = vi.spyOn(console, "error").mockImplementation(() => undefined);
    render(<ErrorBoundary><Broken /></ErrorBoundary>);
    expect(screen.getByRole("heading", { name: "Something went wrong" })).toBeInTheDocument();
    expect(screen.queryByText(/private synthetic ticket marker/)).not.toBeInTheDocument();
    consoleError.mockRestore();
  });
});
