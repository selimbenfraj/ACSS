import { useQuery } from "@tanstack/react-query";
import { Activity, AlertTriangle, ArrowUpRight, CheckCircle2, Clock3, Gauge, Sparkles } from "lucide-react";
import { apiClient } from "../../services/apiClient";
import { EmptyState, ErrorState, LoadingState } from "../../components/feedback/States";
import { Card, PageHeader } from "../../components/ui/PageHeader";
import { DistributionChart, PredictionsChart } from "../../components/charts/Charts";
import { Link } from "react-router-dom";

export function DashboardPage() {
  const summary = useQuery({ queryKey: ["monitoring", "summary"], queryFn: ({ signal }) => apiClient.summary(signal), refetchInterval: 30_000 });
  const models = useQuery({ queryKey: ["monitoring", "models"], queryFn: ({ signal }) => apiClient.models(signal), refetchInterval: 30_000 });
  const predictions = useQuery({ queryKey: ["monitoring", "predictions"], queryFn: ({ signal }) => apiClient.predictions(signal), refetchInterval: 30_000 });

  const model = models.data?.items.find((item) => item.active)
    ?? (models.data?.items.length === 1 ? models.data.items[0] : undefined);
  const distribution = model ? Object.entries(model.class_counts).map(([label, count]) => ({ label, count })).filter((item) => item.count > 0) : [];
  const timeline = (predictions.data?.timeline ?? []).slice().reverse().map((item) => ({
    time: new Date(`${item.bucket_minute}${item.bucket_minute.endsWith("Z") ? "" : "Z"}`).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
    count: item.prediction_count,
  }));
  const totalPredictions = model?.prediction_count ?? 0;
  const metrics = summary.data ? [
    { label: "API requests", value: summary.data.total_requests.toLocaleString(), detail: "Since this process started", icon: Activity, tone: "blue" },
    { label: "Successful requests", value: summary.data.successful_requests.toLocaleString(), detail: "HTTP responses below 400", icon: CheckCircle2, tone: "green" },
    { label: "Average latency", value: summary.data.average_latency_ms === null ? "—" : `${summary.data.average_latency_ms.toFixed(1)} ms`, detail: `${summary.data.latency_observations} recent observations`, icon: Clock3, tone: "violet" },
    { label: "Request error rate", value: `${(summary.data.error_rate * 100).toFixed(1)}%`, detail: `${summary.data.failed_requests} failed requests`, icon: Gauge, tone: "amber" },
  ] : [];

  return <>
    <PageHeader eyebrow="OPERATIONS OVERVIEW" title="Good to see you" description="A live view of the ACSS classification service and its aggregate activity." action={<Link className="button button-primary" to="/classification"><Sparkles size={16} /> Classify a ticket</Link>} />
    {summary.isLoading ? <div className="kpi-grid">{Array.from({ length: 4 }, (_, i) => <div className="kpi-card skeleton" key={i} />)}</div> : summary.error ? <ErrorState title="Monitoring summary unavailable" detail={monitoringError(summary.error)} action={<Link to="/settings" className="text-link">Configure monitoring access</Link>} /> : <div className="kpi-grid">{metrics.map(({ label, value, detail, icon: Icon, tone }) => <article className="kpi-card" key={label}><div className={`kpi-icon ${tone}`}><Icon size={18} /></div><div className="kpi-label">{label}</div><div className="kpi-value">{value}</div><div className="kpi-detail">{detail}</div></article>)}</div>}
    <div className="dashboard-grid charts-grid">
      <Card title="Prediction activity" subtitle="Aggregated counts by minute · last 24 hours" action={<span className="subtle-link"><ArrowUpRight size={14} /> Live data</span>}>
        {predictions.isLoading ? <LoadingState label="Loading prediction aggregates" /> : predictions.error ? <ErrorState detail={monitoringError(predictions.error)} /> : timeline.length ? <PredictionsChart data={timeline} /> : <EmptyState icon={Activity} title="No prediction activity yet" description="The backend has not recorded predictions in this time window." />}
      </Card>
      <Card title="Classification mix" subtitle={model ? `Active model · ${model.model_name} v${model.model_version}` : "Distribution for the active model"}>
        {models.isLoading ? <LoadingState label="Loading model aggregates" /> : models.error ? <ErrorState detail={monitoringError(models.error)} /> : distribution.length ? <DistributionChart data={distribution} /> : <EmptyState icon={Sparkles} title="No class aggregates yet" description="Class counts appear after predictions are recorded by the backend." />}
      </Card>
    </div>
    <div className="dashboard-grid lower-grid">
      <Card title="Serving status" subtitle="Current process state">
        {summary.isLoading ? <LoadingState /> : summary.data ? <div className="serving-status"><span className={`health-orb ${summary.data.active_model ? "online" : "offline"}`} /><div><strong>{summary.data.active_model ? (summary.data.active_model.development_only === true ? "Development placeholder loaded" : "Configured classifier loaded") : "No active model reported"}</strong><p>{summary.data.active_model ? (summary.data.active_model.development_only === true ? "Development-only; not a validated production model." : `${String(summary.data.active_model.model_name)} · v${String(summary.data.active_model.model_version)}`) : "Readiness remains the authoritative serving check."}</p></div><Link to="/system" className="text-link">System health <ArrowUpRight size={14} /></Link></div> : <EmptyState icon={AlertTriangle} title="Status unavailable" description="Open system health to inspect the backend." />}
      </Card>
      <Card title="Prediction volume" subtitle="Recorded by the active model">
        <div className="volume-value">{models.isLoading || !model ? "—" : totalPredictions.toLocaleString()}<span>predictions</span></div>
        {!model && !models.isLoading && <p className="muted">No active model prediction aggregate is available.</p>}
        <p className="muted">No ticket text or individual prediction history is shown in this dashboard.</p>
      </Card>
    </div>
  </>;
}

function monitoringError(error: unknown): string {
  if (error instanceof Error && "status" in error && (error as { status: number }).status === 401) return "Monitoring access was denied. Add the backend monitoring key in Settings; it stays in memory for this session only.";
  if (error instanceof Error && "status" in error && (error as { status: number }).status === 403) return "Your monitoring credentials do not have access to these aggregates.";
  return "The backend monitoring endpoint is unavailable. Check that the API is running.";
}
