import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState, type FormEvent } from "react";
import { ApiError, apiClient } from "../../services/apiClient";
import type { RagDraft, SupportLane, TicketRecord, TriageResult } from "../../types/api";
import { PageHeader } from "../../components/ui/PageHeader";

export function TicketsPage() {
  const queryClient = useQueryClient();
  const [lane, setLane] = useState<SupportLane>("INTERNAL_IT");
  const [language, setLanguage] = useState("");
  const [subject, setSubject] = useState("");
  const [description, setDescription] = useState("");
  const [agentRef, setAgentRef] = useState("");
  const [selected, setSelected] = useState<TicketRecord | null>(null);
  const [triage, setTriage] = useState<TriageResult | null>(null);
  const [ragDraft, setRagDraft] = useState<RagDraft | null>(null);
  const [ragAgentRef, setRagAgentRef] = useState("");
  const [ragFinalText, setRagFinalText] = useState("");
  const tickets = useQuery({ queryKey: ["tickets"], queryFn: ({ signal }) => apiClient.tickets(signal) });
  const create = useMutation({
    mutationFn: () => apiClient.createTicket({ lane, ...(language ? { language_code: language } : {}), subject: subject.trim(), description: description.trim() }),
    onSuccess: async (ticket) => { setSelected(ticket); setTriage(null); setSubject(""); setDescription(""); await queryClient.invalidateQueries({ queryKey: ["tickets"] }); },
  });
  const triageMutation = useMutation({ mutationFn: (ticket: TicketRecord) => apiClient.triageTicket(ticket.id), onSuccess: (result) => setTriage(result) });
  const review = useMutation({
    mutationFn: () => {
      if (!selected || !triage || !agentRef.trim()) throw new Error("Enter a development agent reference");
      return apiClient.reviewTicket(selected.id, { attribute: "priority", action: "ACCEPT", agent_ref: agentRef.trim() });
    },
    onSuccess: async () => {
      if (selected) setSelected(await apiClient.ticket(selected.id));
      await queryClient.invalidateQueries({ queryKey: ["tickets"] });
    },
  });
  const draftMutation = useMutation({
    mutationFn: () => {
      if (!selected) throw new Error("Select a ticket first");
      return apiClient.ragDraft(selected.id);
    },
    onSuccess: (draft) => { setRagDraft(draft); setRagFinalText(draft.draft_text ?? ""); },
  });
  const ragReviewMutation = useMutation({
    mutationFn: (action: "ACCEPT" | "EDIT" | "REJECT") => {
      if (!selected || !ragDraft || !ragAgentRef.trim()) throw new Error("Provide an agent reference");
      return apiClient.reviewRagDraft(selected.id, ragDraft.id, {
        action, agent_ref: ragAgentRef.trim(),
        ...(action === "REJECT" ? {} : { final_text: ragFinalText.trim() }),
      });
    },
    onSuccess: (result) => setRagDraft((current) => current ? { ...current, status: result.action } : current),
  });
  const submit = (event: FormEvent<HTMLFormElement>) => { event.preventDefault(); if (subject.trim() && description.trim()) create.mutate(); };
  const safeError = (error: unknown) => error instanceof ApiError
    ? error.status === 503 ? "Ticket storage or access is unavailable. Confirm the local database bootstrap and development access setting." : "The ACSS API rejected the request."
    : "The request could not be completed.";

  return <>
    <PageHeader eyebrow="DUAL-LANE SUPPORT" title="Tickets & auto-triage" description="Create and review tickets in the internal IT or external customer lane. AI outputs remain recommendations for an agent." />
    <section className="card"><div className="card-heading"><div><h2>Create ticket</h2><p>Ticket content is persisted in the configured application database.</p></div></div>
      <form onSubmit={submit} className="ticket-form">
        <label className="field-label" htmlFor="ticket-lane">Support lane</label>
        <select id="ticket-lane" value={lane} onChange={(event) => setLane(event.target.value as SupportLane)}><option value="INTERNAL_IT">Internal Employee IT Support</option><option value="EXTERNAL_CUSTOMER">External Customer Support</option></select>
        <label className="field-label" htmlFor="ticket-language">Ticket language (optional)</label><select id="ticket-language" value={language} onChange={(event) => setLanguage(event.target.value)}><option value="">Unknown / not specified</option><option value="en">English</option><option value="fr">French</option><option value="ar">Arabic</option></select>
        <label className="field-label" htmlFor="ticket-subject">Subject</label><input id="ticket-subject" value={subject} maxLength={300} onChange={(event) => setSubject(event.target.value)} required />
        <label className="field-label" htmlFor="ticket-description">Description</label><textarea id="ticket-description" value={description} maxLength={20_000} onChange={(event) => setDescription(event.target.value)} required />
        {create.isError && <p role="alert" className="form-error">{safeError(create.error)}</p>}
        <button className="button button-primary" disabled={create.isPending}>{create.isPending ? "Saving…" : "Create ticket"}</button>
      </form>
    </section>
    <section className="card"><div className="card-heading"><div><h2>Ticket queue</h2><p>{tickets.data?.total ?? 0} persisted tickets</p></div></div>
      {tickets.isPending && <p role="status">Loading tickets…</p>}{tickets.isError && <p role="alert" className="form-error">{safeError(tickets.error)}</p>}
      {tickets.data?.items.length === 0 && <p className="muted">No tickets are stored yet.</p>}
      <ul className="ticket-list">{tickets.data?.items.map((ticket) => <li key={ticket.id}><button className="button button-quiet" onClick={() => { setSelected(ticket); setTriage(null); }}>{ticket.subject}</button><span>{ticket.lane.replaceAll("_", " ")} · {ticket.status}</span></li>)}</ul>
    </section>
    {selected && <section className="card" aria-live="polite"><div className="card-heading"><div><h2>{selected.subject}</h2><p>{selected.lane.replaceAll("_", " ")} · {selected.status}</p></div></div><p>{selected.description}</p>
      <div className="triage-result"><h3>Knowledge-assisted response draft</h3><p>Retrieved content is scoped to this ticket lane. Drafts always require an agent decision and are never sent automatically.</p>
        <button className="button button-primary" disabled={draftMutation.isPending} onClick={() => draftMutation.mutate()}>{draftMutation.isPending ? "Searching knowledge…" : "Retrieve evidence and draft"}</button>
        {draftMutation.isError && <p role="alert" className="form-error">{safeError(draftMutation.error)}</p>}
        {ragDraft && <div className="rag-draft-panel"><p role="status"><strong>{ragDraft.evidence_status.replaceAll("_", " ")}</strong> · Human review required · {String(ragDraft.provenance.retrieval_mode ?? "unknown")}</p>
          {ragDraft.escalation_reason && <p>{ragDraft.escalation_reason}</p>}
          {ragDraft.draft_text && <><label className="field-label" htmlFor="rag-final-text">Draft response (editable by agent)</label><textarea id="rag-final-text" value={ragFinalText} maxLength={20_000} onChange={(event) => setRagFinalText(event.target.value)} /></>}
          {ragDraft.evidence.map((item) => <article className="triage-capability" key={item.chunk_id}><strong>{item.title} · v{item.document_version}</strong><p>{item.excerpt}</p><small>{item.section ?? ""}{item.page ? ` · page ${item.page}` : ""}</small></article>)}
          {ragDraft.status === "DRAFT" && <><label className="field-label" htmlFor="rag-agent-ref">Agent reference</label><input id="rag-agent-ref" value={ragAgentRef} onChange={(event) => setRagAgentRef(event.target.value)} maxLength={128} /><div className="knowledge-actions"><button className="button button-primary" disabled={!ragAgentRef.trim() || !ragFinalText.trim() || ragReviewMutation.isPending} onClick={() => ragReviewMutation.mutate("ACCEPT")}>Approve response</button><button className="button button-quiet" disabled={!ragAgentRef.trim() || !ragFinalText.trim() || ragReviewMutation.isPending} onClick={() => ragReviewMutation.mutate("EDIT")}>Save edited response</button><button className="button button-quiet" disabled={!ragAgentRef.trim() || ragReviewMutation.isPending} onClick={() => ragReviewMutation.mutate("REJECT")}>Reject draft</button></div></>}
          {ragReviewMutation.isError && <p role="alert" className="form-error">{safeError(ragReviewMutation.error)}</p>}
          {ragDraft.status !== "DRAFT" && <p role="status">Agent decision recorded: {ragDraft.status}.</p>}
        </div>}
      </div>
      {Object.entries({ Category: selected.approved_category, Priority: selected.approved_priority, Team: selected.assigned_team, Sentiment: selected.approved_sentiment }).some(([, value]) => value !== null) && <div className="triage-capability"><strong>Human-approved values</strong><p>{Object.entries({ Category: selected.approved_category, Priority: selected.approved_priority, Team: selected.assigned_team, Sentiment: selected.approved_sentiment }).filter(([, value]) => value !== null).map(([label, value]) => `${label}: ${value}`).join(" · ")}</p></div>}
      {!triage && <button className="button button-primary" disabled={triageMutation.isPending} onClick={() => triageMutation.mutate(selected)}>{triageMutation.isPending ? "Assessing…" : "Run triage"}</button>}
      {triageMutation.isError && <p role="alert" className="form-error">{safeError(triageMutation.error)}</p>}
      {triage && <div className="triage-result"><p role="status">{triage.requires_manual_review ? "Agent review required" : "Recommendations available"}</p>
        <Capability label="Category" status={triage.category.status} value={triage.category.value} reason={triage.category.reason} provenance={triage.category.model_name ? `${triage.category.model_name} v${triage.category.model_version} · ${triage.category.release_status ?? "unverified"}${triage.category.confidence === null ? "" : ` · ${(triage.category.confidence * 100).toFixed(1)}% estimated confidence`}${triage.category.confidence_calibrated ? " · procedurally calibrated; empirical quality not certified" : ""}` : triage.category.provider ? `${triage.category.provider} v${triage.category.provider_version ?? "unknown"} · ${triage.category.release_status ?? "unverified"}` : undefined} />
        <Capability label="Priority" status={triage.priority.status} value={triage.priority.value} reason={triage.priority.reason} provenance={`${triage.priority.policy_name} v${triage.priority.policy_version}`} />
        <Capability label="Routing" status={triage.routing.status} value={triage.routing.team} reason={triage.routing.reason} provenance={`${triage.routing.policy_name} v${triage.routing.policy_version}`} />
        <Capability label="Sentiment" status={triage.sentiment.status} value={triage.sentiment.value} reason={triage.sentiment.reason} provenance={triage.sentiment.provider ? `${triage.sentiment.provider} ${triage.sentiment.provider_version ?? ""} · ${triage.sentiment.supported_languages.join(", ")}` : undefined} />
        <label className="field-label" htmlFor="agent-ref">Development agent reference</label><input id="agent-ref" value={agentRef} onChange={(event) => setAgentRef(event.target.value)} maxLength={128} />
        <button className="button button-quiet" disabled={!agentRef.trim() || !triage.priority.value || review.isPending} onClick={() => review.mutate()}>Accept priority recommendation</button>
        {review.isError && <p role="alert" className="form-error">{safeError(review.error)}</p>}{review.isSuccess && <p role="status">Agent decision recorded.</p>}
      </div>}
    </section>}
  </>;
}

function Capability({ label, status, value, reason, provenance }: { label: string; status: string; value: string | null; reason: string; provenance?: string }) {
  return <div className="triage-capability"><strong>{label}: {value ?? "No recommendation"}</strong><span>{status}</span>{provenance && <p>{provenance}</p>}<p>{reason}</p></div>;
}
