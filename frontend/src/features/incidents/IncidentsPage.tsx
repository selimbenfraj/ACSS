import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { AlertTriangle, ClipboardCheck } from "lucide-react";
import { apiClient } from "../../services/apiClient";
import { Card, PageHeader, StatusPill } from "../../components/ui/PageHeader";
import { EmptyState, ErrorState, LoadingState } from "../../components/feedback/States";

export function IncidentsPage() {
  const client = useQueryClient();
  const [actor, setActor] = useState("");
  const [reason, setReason] = useState("");
  const incidents = useQuery({ queryKey: ["incidents"], queryFn: ({ signal }) => apiClient.incidents(signal) });
  const alerts = useQuery({ queryKey: ["incident-alerts"], queryFn: ({ signal }) => apiClient.incidentAlerts(signal) });
  const worker = useQuery({ queryKey: ["incident-worker"], queryFn: ({ signal }) => apiClient.incidentWorkerStatus(signal), refetchInterval: 15_000 });
  const review = useMutation({
    mutationFn: ({ id, version, decision }: { id: string; version: number; decision: "CONFIRM" | "DISMISS" }) =>
      apiClient.reviewIncident(id, { expected_version: version, decision, actor_ref: actor.trim(), reason: reason.trim() || undefined }),
    onSuccess: async () => { await client.invalidateQueries({ queryKey: ["incidents"] }); await client.invalidateQueries({ queryKey: ["incident-alerts"] }); },
  });
  const acknowledge = useMutation({
    mutationFn: (id: string) => apiClient.acknowledgeIncidentAlert(id, actor.trim()),
    onSuccess: () => client.invalidateQueries({ queryKey: ["incident-alerts"] }),
  });
  const reviewTicket = useMutation({
    mutationFn: ({ incidentId, ticketId, version, decision }: { incidentId: string; ticketId: string; version: number; decision: "CONFIRM" | "REJECT" }) =>
      apiClient.reviewIncidentTicket(incidentId, ticketId, { expected_version: version, decision, actor_ref: actor.trim() }),
    onSuccess: () => client.invalidateQueries({ queryKey: ["incidents"] }),
  });
  const denied = [incidents.error, alerts.error].some((error) => error instanceof Error && "status" in error && (error as { status: number }).status === 503);

  return <>
    <PageHeader eyebrow="ANOMALY INTELLIGENCE" title="Incidents & alerts" description="Review development anomaly candidates. A detector signal is not a confirmed outage." action={<span className="privacy-label"><AlertTriangle size={15} /> Human confirmation required</span>} />
    {denied && <ErrorState title="Incident access unavailable" detail="Ticket storage, its Chapter 51 migration, or development access is unavailable. No incident data is shown." />}
    <Card title="Anomaly worker" subtitle="Separate development process; this page does not start or schedule it.">
      {worker.isPending ? <LoadingState /> : worker.error ? <ErrorState detail="Worker heartbeat is unavailable." /> : <p role="status">{worker.data.availability} · last cycle {worker.data.last_successful_cycle_at ? new Date(worker.data.last_successful_cycle_at).toLocaleString() : "not recorded"} · lag {worker.data.processing_lag_seconds === null ? "unknown" : `${worker.data.processing_lag_seconds.toFixed(1)} s`} · detector {worker.data.isolation_forest_state}{worker.data.diagnostic_code ? ` · ${worker.data.diagnostic_code}` : ""}</p>}
    </Card>
    <Card title="Reviewer identity" subtitle="Development-only audit label; this is not authentication.">
      <label className="field-label" htmlFor="incident-actor">Reviewer reference</label>
      <input id="incident-actor" value={actor} onChange={(event) => setActor(event.target.value)} maxLength={128} />
      <label className="field-label" htmlFor="incident-reason">Review note (optional)</label>
      <input id="incident-reason" value={reason} onChange={(event) => setReason(event.target.value)} maxLength={500} />
      {(review.isError || acknowledge.isError) && <p role="alert">Review could not be saved. Reload the current record and retry.</p>}
    </Card>
    <div className="monitoring-grid">
      <Card title="Incident candidates" subtitle="Aggregate evidence only" className="wide-card">
        {incidents.isPending ? <LoadingState /> : incidents.error ? <ErrorState detail="Incident candidates are unavailable." /> : incidents.data?.items.length ? <div className="table-scroll"><table><thead><tr><th>Lane</th><th>Service / provenance</th><th>State</th><th>Severity</th><th>Window</th><th>Confirmed tickets</th><th>Ticket suggestions</th><th>Review</th></tr></thead><tbody>{incidents.data.items.map((item) => { const suggestions = item.ticket_suggestions ?? []; return <tr key={item.id}><td>{item.lane.replaceAll("_", " ")}</td><td>{item.service_key}<small className="block">{item.service_provenance}</small></td><td><StatusPill status={item.status} /></td><td>{item.severity}</td><td>{new Date(item.first_observed_at).toLocaleString()}</td><td>{item.related_ticket_count}</td><td>{suggestions.filter((suggestion) => suggestion.status === "SUGGESTED").length}<details><summary>Review suggestions</summary>{suggestions.map((suggestion) => <div key={suggestion.ticket_id} className="inline-actions"><span>Ticket {suggestion.ticket_id.slice(0, 8)} · {suggestion.status}</span>{suggestion.status === "SUGGESTED" && <><button disabled={!actor.trim() || reviewTicket.isPending} onClick={() => reviewTicket.mutate({ incidentId: item.id, ticketId: suggestion.ticket_id, version: suggestion.version, decision: "CONFIRM" })}>Confirm link</button><button disabled={!actor.trim() || reviewTicket.isPending} onClick={() => reviewTicket.mutate({ incidentId: item.id, ticketId: suggestion.ticket_id, version: suggestion.version, decision: "REJECT" })}>Reject link</button></>}</div>)}</details></td><td>{item.status === "SUSPECTED" && <div className="inline-actions"><button disabled={!actor.trim() || review.isPending} onClick={() => review.mutate({ id: item.id, version: item.version, decision: "CONFIRM" })}>Confirm</button><button disabled={!actor.trim() || review.isPending} onClick={() => review.mutate({ id: item.id, version: item.version, decision: "DISMISS" })}>Dismiss</button></div>}</td></tr>; })}</tbody></table></div> : <EmptyState icon={ClipboardCheck} title="No incident candidates" description="No aggregate anomaly candidate has been persisted." />}
      </Card>
      <Card title="Alerts" subtitle="In-application alerts; no external notifications" className="wide-card">
        {alerts.isPending ? <LoadingState /> : alerts.error ? <ErrorState detail="Incident alerts are unavailable." /> : alerts.data?.length ? <div className="table-scroll"><table><thead><tr><th>Lane</th><th>Severity</th><th>Status</th><th>Evidence window</th><th>Action</th></tr></thead><tbody>{alerts.data.map((item) => <tr key={item.id}><td>{item.lane.replaceAll("_", " ")}</td><td>{item.severity}</td><td><StatusPill status={item.status} /></td><td>{String(item.evidence.window_start ?? "Aggregate")}</td><td>{item.status === "OPEN" && <button disabled={!actor.trim() || acknowledge.isPending} onClick={() => acknowledge.mutate(item.id)}>Acknowledge</button>}</td></tr>)}</tbody></table></div> : <EmptyState icon={AlertTriangle} title="No active alerts" description="Alerts appear only after closed, sufficiently supported windows are evaluated." />}
      </Card>
    </div>
  </>;
}
