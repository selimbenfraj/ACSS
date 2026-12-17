import { useQuery } from "@tanstack/react-query";
import { Activity, Database, HeartPulse, Server, ShieldCheck } from "lucide-react";
import { apiClient, ApiError } from "../../services/apiClient";
import { EmptyState, ErrorState, LoadingState } from "../../components/feedback/States";
import { Card, PageHeader, StatusPill } from "../../components/ui/PageHeader";

export function SystemHealthPage() {
  const live = useQuery({ queryKey: ["health", "live"], queryFn: async ({ signal }) => {
    try { return await apiClient.publicHealth("/health/live", signal); } catch (error) { return { status: "unavailable" as const, detail: error instanceof Error ? error.message : "API unavailable" }; }
  }, refetchInterval: 20_000 });
  const ready = useQuery({ queryKey: ["health", "ready"], queryFn: async ({ signal }) => {
    try { return await apiClient.publicHealth("/ready", signal); } catch (error) { return { status: error instanceof ApiError && error.status === 503 ? "not_ready" as const : "unavailable" as const, detail: error instanceof Error ? error.message : "Readiness unavailable" }; }
  }, refetchInterval: 20_000 });
  const monitoring = useQuery({ queryKey: ["monitoring", "health"], queryFn: ({ signal }) => apiClient.monitoringHealth(signal), refetchInterval: 20_000 });

  const rows = [
    { title: "API process", subtitle: "Liveness endpoint · process is responding", icon: Server, status: live.data?.status ?? "unknown", detail: live.data?.detail },
    { title: "API readiness", subtitle: "Ready for the configured workload", icon: HeartPulse, status: ready.data?.status ?? "unknown", detail: ready.data?.detail },
    { title: "Classification model", subtitle: "Configured model serving state", icon: ShieldCheck, status: monitoring.data?.classifier_ready ? "ready" : monitoring.data ? "not_ready" : "unknown", detail: monitoring.data?.model_load_status },
    { title: "Monitoring storage", subtitle: "Aggregate persistence availability", icon: Database, status: monitoring.data?.storage_status ?? "unknown", detail: monitoring.data ? `${monitoring.data.pending_persistence_events} pending · ${monitoring.data.persistence_dropped_events} dropped` : undefined },
  ];

  return <><PageHeader eyebrow="RUNTIME STATUS" title="System health" description="Liveness and readiness are separate checks. A live API process may not have a ready classifier." /><div className="health-banner"><Activity size={18} /><p><strong>Readiness is not production approval.</strong> It reports whether the currently configured workload can serve requests; it does not certify model quality.</p></div><div className="health-grid">{rows.map(({ title, subtitle, icon: Icon, status, detail }) => <Card key={title} title={title} subtitle={subtitle}><div className="health-card-body"><span className="health-icon"><Icon size={20} /></span><StatusPill status={status} /></div>{detail && <p className="health-detail">{detail}</p>}{((title === "API process" && live.isLoading) || (title === "API readiness" && ready.isLoading) || (title.includes("Monitoring") || title.includes("model") ? monitoring.isLoading : false)) && <LoadingState />}</Card>)}</div>{monitoring.error && <ErrorState title="Monitoring health unavailable" detail={monitoring.error instanceof ApiError && (monitoring.error.status === 401 || monitoring.error.status === 403) ? "Monitoring authentication is required. Add the key in Settings for this browser session." : "The protected monitoring health endpoint is unavailable."} />}{!monitoring.data && !monitoring.isLoading && !monitoring.error && <EmptyState title="No monitoring status" description="The backend has not returned monitoring health." />}</>;
}
