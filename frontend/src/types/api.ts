export interface ClassificationRequest {
  text: string;
}

export interface ClassificationResponse {
  label: "Incident" | "Request" | "Problem" | "Change";
  confidence: number;
  model_name: string;
  model_version: string;
}

export type SupportLane = "INTERNAL_IT" | "EXTERNAL_CUSTOMER";
export interface IncidentTicketSuggestion { ticket_id: string; status: "SUGGESTED" | "CONFIRMED" | "REJECTED"; reason_code: string; version: number }
export interface IncidentRecord {
  id: string; lane: SupportLane; service_key: string; service_provenance: string; status: string; severity: string;
  first_observed_at: string; last_observed_at: string; related_ticket_count: number;
  ai_recommendation: Record<string, unknown>; human_decision: Array<Record<string, unknown>> | null;
  version: number; ticket_ids: string[]; ticket_suggestions: IncidentTicketSuggestion[];
}
export interface IncidentAlertRecord {
  id: string; incident_id: string; lane: SupportLane; severity: string; status: string;
  explanation: string; evidence: Record<string, unknown>; acknowledged_by: string | null;
  created_at: string;
}
export interface IncidentWorkerStatus {
  availability: "NOT_CONFIGURED" | "AVAILABLE" | "STALE" | "FAILED";
  status: string; updated_at: string | null; last_successful_cycle_at: string | null;
  heartbeat_age_seconds: number | null; stale_after_seconds: number;
  processing_lag_seconds: number | null; cycle_duration_ms: number | null;
  processed_events: number; consecutive_failures: number;
  isolation_forest_state: string; diagnostic_code: string | null;
}
export type KnowledgeScope = SupportLane | "SHARED_APPROVED";
export interface KnowledgeDocumentRecord {
  row_id: string; document_id: string; version: number; title: string; source_type: string;
  filename: string; lane: SupportLane | null; visibility_scope: KnowledgeScope; language: string | null;
  content_fingerprint: string; ingestion_status: string; index_status: string; dense_index_status: string;
  publication_status: string; active: boolean; chunk_count: number; embedding_model_id: string | null;
  indexing_config_version: string; created_at: string; updated_at: string;
}
export interface KnowledgeDocumentList { items: KnowledgeDocumentRecord[]; page: number; page_size: number; total: number }
export interface RagEvidence {
  chunk_id: string; document_id: string; document_version: number; title: string; page: number | null;
  section: string | null; excerpt: string; score: number; rank: number; retrieval_method: string;
}
export interface RagDraft {
  id: string; ticket_id: string; draft_text: string | null; citations: Array<Record<string, unknown>>;
  evidence: RagEvidence[]; evidence_status: string; requires_human_review: boolean;
  escalation_reason: string | null; suggested_next_steps: string[]; status: string;
  provenance: Record<string, unknown>; latency_ms: number; created_at: string;
}
export interface RagReview { id: string; draft_id: string; action: "ACCEPT" | "EDIT" | "REJECT"; final_text: string | null; reason: string | null; agent_ref: string; created_at: string; original_draft_preserved: boolean }
export type TicketStatus = "OPEN" | "TRIAGED" | "IN_PROGRESS" | "WAITING_FOR_REQUESTER" | "RESOLVED" | "CLOSED";
export type CapabilityStatus = "SUCCESS" | "UNCERTAIN" | "UNSUPPORTED" | "UNAVAILABLE" | "FAILED";

export interface TicketRecord {
  id: string; lane: SupportLane; language_code: string | null; requester_ref: string | null; subject: string; description: string;
  status: TicketStatus; approved_category: string | null; approved_priority: string | null;
  assigned_team: string | null; assigned_agent_ref: string | null; service_id: string | null; service_provenance: string; ai_service_suggestion: string | null; approved_sentiment: string | null;
  resolution: string | null; affected_users: number | null; version: number; created_at: string; updated_at: string;
}
export interface TicketList { items: TicketRecord[]; page: number; page_size: number; total: number }
export interface TriageResult {
  id: string; ticket_id: string; created_at: string; duration_ms: number; requires_manual_review: boolean;
  category: { status: CapabilityStatus; value: string | null; confidence: number | null; provider?: string | null; provider_version?: string | null; model_name: string | null; model_version: string | null; source_run_id: string | null; dataset_provenance: string | null; dataset_version: string | null; anonymizer_version: string | null; confidence_method: string | null; confidence_calibrated: boolean | null; release_status?: string | null; reason: string };
  priority: { status: CapabilityStatus; value: string | null; policy_name: string; policy_version: string; policy_fingerprint: string; evidence: string[]; reason: string };
  routing: { status: CapabilityStatus; team: string | null; policy_name: string; policy_version: string; policy_fingerprint: string; reason: string; manual_review: boolean };
  sentiment: { status: CapabilityStatus; value: string; confidence: number | null; provider: string | null; provider_version?: string | null; supported_languages: string[]; reason: string };
}

export interface ApiErrorBody {
  detail: string;
}

export interface ModelSnapshot {
  model_name: string;
  model_version: string;
  prediction_count: number;
  prediction_errors: number;
  error_rate: number;
  class_counts: Record<string, number>;
  class_proportions: Record<string, number>;
  average_prediction_latency_ms: number | null;
  p50_prediction_latency_ms: number | null;
  p95_prediction_latency_ms: number | null;
  p99_prediction_latency_ms: number | null;
}

export interface MonitoringSummary {
  counter_scope: string;
  started_at: string;
  uptime_seconds: number;
  total_requests: number;
  successful_requests: number;
  failed_requests: number;
  error_rate: number;
  requests_by_status: Record<string, number>;
  errors_by_type: Record<string, number>;
  errors_by_endpoint: Record<string, number>;
  average_latency_ms: number | null;
  p50_latency_ms: number | null;
  p95_latency_ms: number | null;
  p99_latency_ms: number | null;
  latency_window_seconds: number;
  latency_observations: number;
  model_load_status: string;
  model_loads_total: number;
  model_load_failures: number;
  model_load_duration_ms: number | null;
  active_model: Record<string, string | boolean> | null;
  storage_available: boolean;
  storage_status: string;
  persistence_dropped_events: number;
  storage_errors: number;
  pending_persistence_events: number;
  models: ModelSnapshot[];
}

export interface RequestAggregate {
  endpoint: string;
  method: string;
  status_code: number;
  latest_bucket: string;
  total_requests: number;
  successful_requests: number;
  failed_requests: number;
  total_latency_ms: number;
  latency_observations: number;
}

export interface RequestsResponse {
  since_minutes: number;
  limit: number;
  storage_status: string;
  aggregation_scope: string;
  items: RequestAggregate[];
}

export interface LatencyResponse {
  counter_scope: string;
  historical_aggregation_scope: string;
  window_seconds: number;
  observations: number;
  average_latency_ms: number | null;
  p50_latency_ms: number | null;
  p95_latency_ms: number | null;
  p99_latency_ms: number | null;
  historical_request_aggregates: RequestAggregate[];
  storage_status: string;
}

export interface ModelAggregate extends ModelSnapshot {
  active: boolean;
  development_only: boolean | null;
  model_load_status: string;
  model_load_count: number;
  model_load_failures: number;
  model_load_duration_ms: number | null;
  prediction_error_rate: number;
  class_proportions: Record<string, number>;
}

export interface ModelsResponse {
  since_minutes: number;
  limit: number;
  active_model_name: string | null;
  active_model_version: string | null;
  active_model_scope: string;
  aggregation_scope: string;
  storage_status: string;
  items: ModelAggregate[];
}

export interface PredictionAggregate {
  model_name: string;
  model_version: string;
  predicted_label: string;
  prediction_count: number;
  proportion: number;
}

export interface PredictionTimeline {
  bucket_minute: string;
  model_name: string;
  model_version: string;
  prediction_count: number;
}

export interface PredictionsResponse {
  since_minutes: number;
  limit: number;
  storage_status: string;
  aggregation_scope: string;
  items: PredictionAggregate[];
  timeline: PredictionTimeline[];
}

export interface ErrorAggregate {
  endpoint: string;
  error_type: string;
  status_code: number;
  latest_bucket: string;
  error_count: number;
}

export interface ErrorsResponse {
  total_request_errors_since_start: number;
  error_rate_since_start: number;
  since_minutes: number;
  limit: number;
  storage_status: string;
  request_counter_scope: string;
  aggregation_scope: string;
  items: ErrorAggregate[];
}

export interface MonitoringHealth {
  status: string;
  storage_status: string;
  storage_available: boolean;
  pending_persistence_events: number;
  persistence_dropped_events: number;
  model_load_status: string;
  classifier_ready: boolean;
  counter_scope: string;
}

export interface HealthResult {
  status: "healthy" | "degraded" | "live" | "ready" | "not_ready" | "unavailable";
  detail?: string;
}

export interface MlflowShowcaseRun {
  run_id: string;
  name: string;
  status: string;
  metrics: Record<string, number>;
  tags: Record<string, string>;
  started_at: number;
}

export interface MlflowShowcaseExperiment {
  experiment_id: string;
  name: string;
  runs: MlflowShowcaseRun[];
}

export interface MlflowShowcaseResponse {
  state: "available";
  tracking_uri: string;
  ui_url: string;
  experiments: MlflowShowcaseExperiment[];
  registry_available: boolean;
  registered_models: { name: string; latest_versions: { version: string; status: string }[]; aliases: Record<string, string> }[];
  read_only: true;
}
