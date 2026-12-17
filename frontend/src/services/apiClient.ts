import type {
  ClassificationRequest,
  ClassificationResponse,
  ErrorsResponse,
  HealthResult,
  IncidentRecord,
  IncidentAlertRecord,
  IncidentWorkerStatus,
  LatencyResponse,
  ModelsResponse,
  MlflowShowcaseResponse,
  MonitoringHealth,
  MonitoringSummary,
  PredictionsResponse,
  RequestsResponse,
  SupportLane,
  TicketList,
  TicketRecord,
  TriageResult,
} from "../types/api";

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL ?? "").replace(/\/$/, "");
const REQUEST_TIMEOUT_MS = 12_000;

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

const CLASSIFICATION_LABELS = new Set(["Incident", "Request", "Problem", "Change"]);

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

function isNullableNumber(value: unknown): value is number | null {
  return value === null || isFiniteNumber(value);
}

function isNumberRecord(value: unknown): value is Record<string, number> {
  return isRecord(value) && Object.values(value).every(isFiniteNumber);
}

function isRequestAggregate(value: unknown): boolean {
  return isRecord(value)
    && typeof value.endpoint === "string"
    && typeof value.method === "string"
    && isFiniteNumber(value.status_code)
    && typeof value.latest_bucket === "string"
    && isFiniteNumber(value.total_requests)
    && isFiniteNumber(value.successful_requests)
    && isFiniteNumber(value.failed_requests)
    && isFiniteNumber(value.total_latency_ms)
    && isFiniteNumber(value.latency_observations);
}

function checkedResponse<T>(value: unknown, valid: (body: Record<string, unknown>) => boolean): T {
  if (!isRecord(value) || !valid(value)) {
    throw new ApiError("The API returned an invalid response", 502);
  }
  return value as T;
}

function parseClassificationResponse(value: unknown): ClassificationResponse {
  if (
    !isRecord(value)
    || typeof value.label !== "string"
    || !CLASSIFICATION_LABELS.has(value.label)
    || typeof value.confidence !== "number"
    || !Number.isFinite(value.confidence)
    || value.confidence < 0
    || value.confidence > 1
    || typeof value.model_name !== "string"
    || !value.model_name.trim()
    || typeof value.model_version !== "string"
    || !value.model_version.trim()
  ) {
    throw new ApiError("The API returned an invalid classification response", 502);
  }
  return value as unknown as ClassificationResponse;
}

function requestUrl(path: string): string {
  return `${API_BASE_URL}${path}`;
}

async function request<T>(
  path: string,
  options: RequestInit = {},
  monitoringKey?: string,
): Promise<T> {
  const controller = new AbortController();
  const timeout = globalThis.setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
  const parentSignal = options.signal;
  const cancelFromParent = () => controller.abort();
  parentSignal?.addEventListener("abort", cancelFromParent, { once: true });
  const headers = new Headers(options.headers);
  if (options.body !== undefined) headers.set("Content-Type", "application/json");
  if (monitoringKey) headers.set("X-ACSS-Monitoring-Key", monitoringKey);
  try {
    const response = await fetch(requestUrl(path), {
      ...options,
      headers,
      signal: controller.signal,
      credentials: "omit",
    });
    const body: unknown = await response.json().catch(() => null);
    if (!response.ok) {
      const safeMessage = response.status === 401 || response.status === 403
        ? "Monitoring access was denied"
        : response.status >= 500
          ? "The ACSS service is temporarily unavailable"
          : "The ACSS API rejected the request";
      throw new ApiError(safeMessage, response.status);
    }
    if (!isRecord(body)) throw new ApiError("The API returned an invalid JSON response", response.status);
    return body as T;
  } catch (error) {
    if (error instanceof ApiError) throw error;
    if (controller.signal.aborted) throw new ApiError("Request timed out or was cancelled", 0);
    throw new ApiError("Unable to reach the ACSS API", 0);
  } finally {
    globalThis.clearTimeout(timeout);
    parentSignal?.removeEventListener("abort", cancelFromParent);
  }
}

export const apiClient = {
  incidents(signal?: AbortSignal) {
    return request<unknown>("/api/v1/incidents?limit=100", { signal }).then((body) =>
      checkedResponse<{ items: IncidentRecord[]; total: number }>(body, (value) =>
        Array.isArray(value.items) && isFiniteNumber(value.total)
        && value.items.every((item) => isRecord(item) && typeof item.id === "string" && typeof item.lane === "string" && typeof item.status === "string"),
      ),
    );
  },
  incidentAlerts(signal?: AbortSignal) {
    return request<unknown>("/api/v1/incidents/alerts?limit=100", { signal }).then((body) => {
      if (!Array.isArray(body) || !body.every((item) => isRecord(item) && typeof item.id === "string" && typeof item.status === "string")) {
        throw new ApiError("The API returned an invalid incident alert response", 502);
      }
      return body as IncidentAlertRecord[];
    });
  },
  incidentWorkerStatus(signal?: AbortSignal) {
    return request<unknown>("/api/v1/incidents/worker/status", { signal }).then((body) =>
      checkedResponse<IncidentWorkerStatus>(body, (value) =>
        ["NOT_CONFIGURED", "AVAILABLE", "STALE", "FAILED"].includes(String(value.availability))
        && typeof value.status === "string"
        && (value.updated_at === null || typeof value.updated_at === "string")
        && typeof value.stale_after_seconds === "number"
        && typeof value.processed_events === "number"
        && typeof value.consecutive_failures === "number"
        && typeof value.isolation_forest_state === "string"),
    );
  },
  reviewIncident(id: string, payload: { expected_version: number; decision: "CONFIRM" | "INVESTIGATING" | "MITIGATED" | "RESOLVED" | "DISMISS"; actor_ref: string; reason?: string }, signal?: AbortSignal) {
    return request<unknown>(`/api/v1/incidents/${encodeURIComponent(id)}/review`, { method: "PATCH", body: JSON.stringify(payload), signal }).then((body) =>
      checkedResponse<IncidentRecord>(body, (value) => typeof value.id === "string" && typeof value.version === "number"),
    );
  },
  reviewIncidentTicket(incidentId: string, ticketId: string, payload: { expected_version: number; decision: "CONFIRM" | "REJECT"; actor_ref: string }, signal?: AbortSignal) {
    return request<unknown>(`/api/v1/incidents/${encodeURIComponent(incidentId)}/tickets/${encodeURIComponent(ticketId)}/review`, { method: "PATCH", body: JSON.stringify(payload), signal }).then((body) =>
      checkedResponse<IncidentRecord>(body, (value) => typeof value.id === "string" && Array.isArray(value.ticket_suggestions)),
    );
  },
  acknowledgeIncidentAlert(id: string, actorRef: string, signal?: AbortSignal) {
    return request<unknown>(`/api/v1/incidents/alerts/${encodeURIComponent(id)}/acknowledge?actor_ref=${encodeURIComponent(actorRef)}`, { method: "POST", signal }).then((body) =>
      checkedResponse<IncidentAlertRecord>(body, (value) => typeof value.id === "string" && typeof value.status === "string"),
    );
  },
  classify(payload: ClassificationRequest, signal?: AbortSignal) {
    return request<ClassificationResponse>("/api/v1/ai/classify", {
      method: "POST",
      body: JSON.stringify(payload),
      signal,
    }).then(parseClassificationResponse);
  },
  createTicket(payload: { lane: SupportLane; language_code?: string; subject: string; description: string; affected_users?: number }, signal?: AbortSignal) {
    return request<unknown>("/api/v1/tickets", { method: "POST", body: JSON.stringify(payload), signal }).then((body) =>
      checkedResponse<TicketRecord>(body, (value) => typeof value.id === "string" && typeof value.subject === "string" && typeof value.lane === "string" && typeof value.status === "string"),
    );
  },
  tickets(signal?: AbortSignal) {
    return request<unknown>("/api/v1/tickets?page=1&page_size=50", { signal }).then((body) =>
      checkedResponse<TicketList>(body, (value) => Array.isArray(value.items) && isFiniteNumber(value.total) && value.items.every((item) => isRecord(item) && typeof item.id === "string" && typeof item.subject === "string")),
    );
  },
  ticket(ticketId: string, signal?: AbortSignal) {
    return request<TicketRecord>(`/api/v1/tickets/${encodeURIComponent(ticketId)}`, { signal });
  },
  triageTicket(ticketId: string, signal?: AbortSignal) {
    return request<unknown>(`/api/v1/tickets/${encodeURIComponent(ticketId)}/triage`, { method: "POST", signal }).then((body) =>
      checkedResponse<TriageResult>(body, (value) => typeof value.ticket_id === "string" && typeof value.requires_manual_review === "boolean" && isRecord(value.category) && isRecord(value.priority) && isRecord(value.routing) && isRecord(value.sentiment)),
    );
  },
  reviewTicket(ticketId: string, payload: { attribute: string; action: "ACCEPT" | "OVERRIDE" | "REJECT"; final_value?: string; override_reason?: string; agent_ref: string }, signal?: AbortSignal) {
    return request<unknown>(`/api/v1/tickets/${encodeURIComponent(ticketId)}/review`, { method: "POST", body: JSON.stringify(payload), signal }).then((body) =>
      checkedResponse<Record<string, unknown>>(body, (value) => typeof value.id === "string" && typeof value.action === "string" && typeof value.attribute === "string"),
    );
  },
  summary(signal?: AbortSignal) {
    return request<unknown>("/api/v1/monitoring/summary", { signal }, monitoringKey()).then((body) =>
      checkedResponse<MonitoringSummary>(body, (value) =>
        typeof value.started_at === "string"
        && isFiniteNumber(value.total_requests)
        && isFiniteNumber(value.successful_requests)
        && isFiniteNumber(value.failed_requests)
        && isFiniteNumber(value.error_rate)
        && isNullableNumber(value.average_latency_ms)
        && isFiniteNumber(value.latency_observations)
        && Array.isArray(value.models),
      ),
    );
  },
  requests(signal?: AbortSignal) {
    return request<unknown>("/api/v1/monitoring/requests?since_minutes=1440&limit=100", { signal }, monitoringKey()).then((body) =>
      checkedResponse<RequestsResponse>(body, (value) => Array.isArray(value.items) && value.items.every(isRequestAggregate)),
    );
  },
  latency(signal?: AbortSignal) {
    return request<unknown>("/api/v1/monitoring/latency?since_minutes=1440&limit=100", { signal }, monitoringKey()).then((body) =>
      checkedResponse<LatencyResponse>(body, (value) =>
        isFiniteNumber(value.window_seconds)
        && isFiniteNumber(value.observations)
        && isNullableNumber(value.average_latency_ms)
        && isNullableNumber(value.p50_latency_ms)
        && isNullableNumber(value.p95_latency_ms)
        && isNullableNumber(value.p99_latency_ms)
        && Array.isArray(value.historical_request_aggregates)
        && value.historical_request_aggregates.every(isRequestAggregate),
      ),
    );
  },
  models(signal?: AbortSignal) {
    return request<unknown>("/api/v1/monitoring/models?since_minutes=1440&limit=100", { signal }, monitoringKey()).then((body) =>
      checkedResponse<ModelsResponse>(body, (value) =>
        Array.isArray(value.items)
        && value.items.every((item) => isRecord(item)
          && typeof item.model_name === "string"
          && typeof item.model_version === "string"
          && isFiniteNumber(item.prediction_count)
          && isFiniteNumber(item.prediction_errors)
          && typeof item.active === "boolean"
          && isNumberRecord(item.class_counts)
          && isFiniteNumber(item.prediction_error_rate)
          && isNullableNumber(item.average_prediction_latency_ms)),
      ),
    );
  },
  predictions(signal?: AbortSignal) {
    return request<unknown>("/api/v1/monitoring/predictions?since_minutes=1440&limit=100", { signal }, monitoringKey()).then((body) =>
      checkedResponse<PredictionsResponse>(body, (value) =>
        Array.isArray(value.items)
        && value.items.every((item) => isRecord(item)
          && typeof item.model_name === "string"
          && typeof item.model_version === "string"
          && typeof item.predicted_label === "string"
          && isFiniteNumber(item.prediction_count)
          && isFiniteNumber(item.proportion))
        && Array.isArray(value.timeline)
        && value.timeline.every((item) => isRecord(item)
          && typeof item.bucket_minute === "string"
          && typeof item.model_name === "string"
          && typeof item.model_version === "string"
          && isFiniteNumber(item.prediction_count)),
      ),
    );
  },
  errors(signal?: AbortSignal) {
    return request<unknown>("/api/v1/monitoring/errors?since_minutes=1440&limit=100", { signal }, monitoringKey()).then((body) =>
      checkedResponse<ErrorsResponse>(body, (value) =>
        Array.isArray(value.items)
        && value.items.every((item) => isRecord(item)
          && typeof item.endpoint === "string"
          && typeof item.error_type === "string"
          && isFiniteNumber(item.status_code)
          && typeof item.latest_bucket === "string"
          && isFiniteNumber(item.error_count)),
      ),
    );
  },
  monitoringHealth(signal?: AbortSignal) {
    return request<unknown>("/api/v1/monitoring/health", { signal }, monitoringKey()).then((body) =>
      checkedResponse<MonitoringHealth>(body, (value) =>
        typeof value.status === "string"
        && typeof value.storage_status === "string"
        && typeof value.storage_available === "boolean"
        && isFiniteNumber(value.pending_persistence_events)
        && isFiniteNumber(value.persistence_dropped_events)
        && typeof value.model_load_status === "string"
        && typeof value.classifier_ready === "boolean"
        && typeof value.counter_scope === "string",
      ),
    );
  },
  publicHealth(path: "/health/live" | "/ready", signal?: AbortSignal) {
    return request<unknown>(path, { signal }).then((body) =>
      checkedResponse<HealthResult>(body, (value) =>
        ["healthy", "degraded", "live", "ready", "not_ready", "unavailable"].includes(String(value.status)),
      ),
    );
  },
  mlflowShowcase(signal?: AbortSignal) {
    return request<unknown>("/api/v1/mlflow/showcase", { signal }).then((body) =>
      checkedResponse<MlflowShowcaseResponse>(body, (value) =>
        value.state === "available"
        && typeof value.tracking_uri === "string"
        && typeof value.ui_url === "string"
        && Array.isArray(value.experiments)
        && value.experiments.every((experiment) => isRecord(experiment)
          && typeof experiment.experiment_id === "string"
          && typeof experiment.name === "string"
          && Array.isArray(experiment.runs))
        && typeof value.registry_available === "boolean"
        && Array.isArray(value.registered_models)
        && value.read_only === true,
      ),
    );
  },
  ragDraft(ticketId: string, signal?: AbortSignal) {
    return request<unknown>(`/api/v1/tickets/${encodeURIComponent(ticketId)}/drafts`, { method: "POST", signal }).then((body) =>
      checkedResponse<import("../types/api").RagDraft>(body, (value) => typeof value.id === "string" && typeof value.ticket_id === "string" && typeof value.evidence_status === "string" && Array.isArray(value.evidence) && typeof value.requires_human_review === "boolean"),
    );
  },
  ragDrafts(ticketId: string, signal?: AbortSignal) {
    return request<unknown>(`/api/v1/tickets/${encodeURIComponent(ticketId)}/drafts`, { signal }).then((body) =>
      checkedResponse<{ items: import("../types/api").RagDraft[] }>(body, (value) => Array.isArray(value.items)),
    );
  },
  reviewRagDraft(ticketId: string, draftId: string, payload: { action: "ACCEPT" | "EDIT" | "REJECT"; final_text?: string; reason?: string; agent_ref: string }, signal?: AbortSignal) {
    return request<unknown>(`/api/v1/tickets/${encodeURIComponent(ticketId)}/drafts/${encodeURIComponent(draftId)}/review`, { method: "POST", body: JSON.stringify(payload), signal }).then((body) =>
      checkedResponse<import("../types/api").RagReview>(body, (value) => typeof value.id === "string" && typeof value.draft_id === "string" && typeof value.action === "string"),
    );
  },
  knowledgeDocuments(signal?: AbortSignal) {
    return request<unknown>("/api/v1/knowledge/documents?page=1&page_size=100", { signal }).then((body) =>
      checkedResponse<import("../types/api").KnowledgeDocumentList>(body, (value) => Array.isArray(value.items) && isFiniteNumber(value.total)),
    );
  },
  async uploadKnowledgeDocument(file: File, metadata: { title: string; visibility_scope: import("../types/api").KnowledgeScope; language?: string; shared_approval_ref?: string }, signal?: AbortSignal) {
    const controller = new AbortController();
    const timeout = globalThis.setTimeout(() => controller.abort(), 30_000);
    const cancel = () => controller.abort();
    signal?.addEventListener("abort", cancel, { once: true });
    const query = new URLSearchParams({ title: metadata.title, visibility_scope: metadata.visibility_scope });
    if (metadata.language) query.set("language", metadata.language);
    if (metadata.shared_approval_ref) query.set("shared_approval_ref", metadata.shared_approval_ref);
    try {
      const response = await fetch(requestUrl(`/api/v1/knowledge/documents?${query}`), {
        method: "POST", body: file, credentials: "omit", signal: controller.signal,
        headers: { "X-Document-Filename": file.name },
      });
      const body: unknown = await response.json().catch(() => null);
      if (!response.ok) throw new ApiError("Knowledge ingestion was rejected", response.status);
      return checkedResponse<import("../types/api").KnowledgeDocumentRecord>(body, (value) => typeof value.row_id === "string" && typeof value.document_id === "string");
    } catch (error) {
      if (error instanceof ApiError) throw error;
      throw new ApiError(controller.signal.aborted ? "Upload timed out or was cancelled" : "Unable to upload the document", controller.signal.aborted ? 0 : 503);
    } finally {
      globalThis.clearTimeout(timeout);
      signal?.removeEventListener("abort", cancel);
    }
  },
  knowledgeAction(rowId: string, action: "ingest" | "reindex" | "approve" | "retire", signal?: AbortSignal) {
    const path = action === "approve" || action === "retire"
      ? `/api/v1/knowledge/documents/${encodeURIComponent(rowId)}/publication?status=${action === "approve" ? "APPROVED" : "RETIRED"}`
      : `/api/v1/knowledge/documents/${encodeURIComponent(rowId)}/${action}`;
    return request<unknown>(path, { method: action === "approve" || action === "retire" ? "PATCH" : "POST", signal }).then((body) =>
      checkedResponse<import("../types/api").KnowledgeDocumentRecord>(body, (value) => typeof value.row_id === "string" && typeof value.document_id === "string"),
    );
  },
};

let currentMonitoringKey: string | undefined;

export function setMonitoringKey(key: string | undefined): void {
  currentMonitoringKey = key?.trim() || undefined;
}

function monitoringKey(): string | undefined {
  return currentMonitoringKey;
}

export function resetMonitoringKeyForTests(): void {
  currentMonitoringKey = undefined;
}

export { API_BASE_URL, REQUEST_TIMEOUT_MS, requestUrl };
