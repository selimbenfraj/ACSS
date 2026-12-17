import { useQuery } from "@tanstack/react-query";
import { Activity, AlertTriangle, Clock3, Database, Gauge, ShieldAlert } from "lucide-react";
import { apiClient } from "../../services/apiClient";
import { EmptyState, ErrorState, LoadingState } from "../../components/feedback/States";
import { Card, PageHeader, StatusPill } from "../../components/ui/PageHeader";
import { BarMetricsChart } from "../../components/charts/Charts";

export function MonitoringPage() {
  const latency = useQuery({ queryKey: ["monitoring", "latency"], queryFn: ({ signal }) => apiClient.latency(signal) });
  const models = useQuery({ queryKey: ["monitoring", "models"], queryFn: ({ signal }) => apiClient.models(signal) });
  const errors = useQuery({ queryKey: ["monitoring", "errors"], queryFn: ({ signal }) => apiClient.errors(signal) });
  const requests = useQuery({ queryKey: ["monitoring", "requests"], queryFn: ({ signal }) => apiClient.requests(signal) });
  const requestBars = (requests.data?.items ?? []).map((item) => ({ name: `${item.method} ${item.endpoint}`, value: item.latency_observations ? item.total_latency_ms / item.latency_observations : 0 }));
  const errorBars = (errors.data?.items ?? []).map((item) => ({ name: `${item.error_type} · ${item.endpoint}`, value: item.error_count }));
  const queries = [latency, models, errors, requests];
  const denied = queries.some((query) => query.error instanceof Error && "status" in query.error && [401, 403].includes((query.error as { status: number }).status));

  return <>
    <PageHeader eyebrow="SERVICE TELEMETRY" title="Monitoring" description="Aggregate request, prediction, model and persistence telemetry from the backend." action={<span className="privacy-label"><ShieldAlert size={15} /> Aggregate data only</span>} />
    {denied && <ErrorState title="Monitoring access required" detail="The monitoring API rejected its key (HTTP 401/403). Configure a key in Settings; it is held only in memory and is never saved in browser storage." />}
    <div className="monitoring-grid">
      <Card title="API latency by route" subtitle="Average across returned aggregate observations">{latency.isLoading || requests.isLoading ? <LoadingState /> : latency.error || requests.error ? <ErrorState detail="Latency aggregates are unavailable." /> : requestBars.length ? <BarMetricsChart data={requestBars} dataKey="value" label="Average latency (ms)" /> : <EmptyState icon={Clock3} title="No request aggregates" description="The backend has no persisted request observations for this window." />}</Card>
      <Card title="Error categories" subtitle="Counts from aggregate error records">{errors.isLoading ? <LoadingState /> : errors.error ? <ErrorState detail="Error aggregates are unavailable." /> : errorBars.length ? <BarMetricsChart data={errorBars} dataKey="value" label="Errors" /> : <EmptyState icon={Activity} title="No errors recorded" description="There are no matching aggregate error events." />}</Card>
      <Card title="Model serving" subtitle="Versions reported by this backend process" className="wide-card">{models.isLoading ? <LoadingState /> : models.error ? <ErrorState detail="Model monitoring is unavailable." /> : models.data?.items.length ? <div className="table-scroll"><table><thead><tr><th>Model</th><th>Version</th><th>State</th><th>Predictions</th><th>Errors</th><th>Avg. prediction latency</th></tr></thead><tbody>{models.data.items.map((model) => <tr key={`${model.model_name}:${model.model_version}`}><td className="strong-cell">{model.model_name}{model.development_only && <small>Development placeholder</small>}</td><td>{model.model_version}</td><td><StatusPill status={model.active ? "active" : model.model_load_status} /></td><td>{model.prediction_count.toLocaleString()}</td><td>{model.prediction_errors.toLocaleString()} <span className="muted">({(model.prediction_error_rate * 100).toFixed(1)}%)</span></td><td>{model.average_prediction_latency_ms === null ? "—" : `${model.average_prediction_latency_ms.toFixed(1)} ms`}</td></tr>)}</tbody></table></div> : <EmptyState icon={Gauge} title="No model aggregates" description="Model metrics appear after the backend records model load or prediction events." />}</Card>
      <Card title="Request aggregates" subtitle="Grouped endpoint and status information" className="wide-card">{requests.isLoading ? <LoadingState /> : requests.error ? <ErrorState detail="Request aggregates are unavailable." /> : requests.data?.items.length ? <div className="table-scroll"><table><thead><tr><th>Endpoint</th><th>Method</th><th>Status</th><th>Requests</th><th>Failed</th><th>Latest bucket</th></tr></thead><tbody>{requests.data.items.map((item, index) => <tr key={`${item.endpoint}:${item.method}:${item.status_code}:${index}`}><td className="mono-cell">{item.endpoint}</td><td>{item.method}</td><td><StatusPill status={String(item.status_code)} /></td><td>{item.total_requests.toLocaleString()}</td><td>{item.failed_requests.toLocaleString()}</td><td>{formatBucket(item.latest_bucket)}</td></tr>)}</tbody></table></div> : <EmptyState icon={Database} title="No request history" description="Aggregate request records will appear here when monitoring storage is available." />}</Card>
      <Card title="Storage scope" subtitle="Interpretation notes"><div className="scope-note"><AlertTriangle size={17} /><p>Process counters reset on restart. Historical SQLite aggregates are best-effort shared storage; they are not a durable event stream or per-ticket audit log.</p></div><div className="scope-list"><span>Latency window</span><b>{latency.data ? `${Math.round(latency.data.window_seconds / 60)} minutes` : "—"}</b><span>Persistence</span><b>{requests.data ? requests.data.storage_status : "—"}</b></div></Card>
    </div>
  </>;
}

function formatBucket(value: string): string {
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString();
}
