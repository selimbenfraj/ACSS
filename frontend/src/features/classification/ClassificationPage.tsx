import { useMutation } from "@tanstack/react-query";
import { Check, CircleAlert, RotateCcw, Send, ShieldCheck, Sparkles } from "lucide-react";
import { useEffect, useRef, useState, type FormEvent } from "react";
import { ApiError, apiClient } from "../../services/apiClient";
import type { ClassificationResponse } from "../../types/api";
import { PageHeader } from "../../components/ui/PageHeader";

const MAX_TEXT_LENGTH = 10_000;

export function ClassificationPage() {
  const [text, setText] = useState("");
  const [validation, setValidation] = useState("");
  const [requestCancelled, setRequestCancelled] = useState(false);
  const activeRequest = useRef<AbortController | null>(null);
  const mutation = useMutation({
    mutationFn: async (value: string) => {
      const controller = new AbortController();
      activeRequest.current = controller;
      try {
        return await apiClient.classify({ text: value }, controller.signal);
      } finally {
        if (activeRequest.current === controller) activeRequest.current = null;
      }
    },
  });
  useEffect(() => () => activeRequest.current?.abort(), []);
  const submit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (mutation.isPending || activeRequest.current) return;
    const trimmed = text.trim();
    if (!trimmed) { setValidation("Enter ticket text before submitting."); return; }
    if (trimmed.length > MAX_TEXT_LENGTH) { setValidation(`Ticket text must be ${MAX_TEXT_LENGTH.toLocaleString()} characters or fewer.`); return; }
    setValidation("");
    setRequestCancelled(false);
    mutation.reset();
    mutation.mutate(trimmed);
  };
  const clear = () => { if (activeRequest.current) { setRequestCancelled(true); activeRequest.current.abort(); } setText(""); setValidation(""); mutation.reset(); };
  const cancel = () => { setRequestCancelled(true); activeRequest.current?.abort(); };
  const errorMessage = requestCancelled ? "" : mutation.error instanceof ApiError
    ? mutation.error.status === 422 ? "The API rejected this request. Check the ticket text and try again."
      : mutation.error.status === 503 ? "Classification is currently unavailable. The configured model may not be ready."
        : "The API could not complete this classification. Please retry."
    : mutation.error ? "Unable to connect to the ACSS API. Check your connection and retry." : "";

  return <>
    <PageHeader eyebrow="AI WORKFLOW" title="Classify a ticket" description="Submit one support ticket to the ACSS classification endpoint." />
    <div className="classification-layout">
      <section className="card classification-form-card"><div className="card-heading"><div><h2>Ticket details</h2><p>Input is sent to the configured ACSS API and is not saved by this page.</p></div><span className="privacy-label"><ShieldCheck size={15} /> Private input</span></div>
        <form onSubmit={submit} noValidate>
          <label className="field-label" htmlFor="ticket-text">Ticket text</label>
          <textarea id="ticket-text" name="text" value={text} disabled={mutation.isPending} onChange={(event) => { setText(event.target.value); setValidation(""); }} maxLength={MAX_TEXT_LENGTH} placeholder="Describe the support issue or request…" aria-describedby="ticket-help ticket-count ticket-validation" />
          <div className="field-meta"><span id="ticket-help">Avoid adding unnecessary personal or confidential information.</span><span id="ticket-count">{text.length.toLocaleString()} / {MAX_TEXT_LENGTH.toLocaleString()}</span></div>
          {validation && <p className="form-error" id="ticket-validation" role="alert"><CircleAlert size={15} />{validation}</p>}
          {mutation.isError && !requestCancelled && <p className="form-error" role="alert"><CircleAlert size={15} />{errorMessage}</p>}
          {requestCancelled && !mutation.isPending && <p className="muted" role="status">Request cancelled.</p>}
          <div className="form-actions"><button className="button button-primary" type="submit" disabled={mutation.isPending}>{mutation.isPending ? <><span className="button-spinner" /> Classifying…</> : <><Send size={15} /> Classify ticket</>}</button>{mutation.isPending && <button className="button button-quiet" type="button" onClick={cancel}>Cancel request</button>}<button className="button button-quiet" type="button" onClick={clear} disabled={!text && !mutation.data && !mutation.error}><RotateCcw size={15} /> Clear</button></div>
        </form>
      </section>
      <aside className="classification-aside"><div className="info-card"><div className="info-icon"><ShieldCheck size={18} /></div><h3>Privacy by design</h3><p>The frontend does not store ticket text in browser storage. Backend monitoring records aggregates, not request bodies.</p></div><div className="info-card muted-card"><div className="info-icon purple"><Sparkles size={18} /></div><h3>Confidence is an estimate</h3><p>The API returns the classifier’s confidence field. It may not be empirically calibrated.</p></div></aside>
    </div>
    {mutation.data && <ClassificationResult result={mutation.data} onRetry={() => mutation.mutate(text.trim())} />}
  </>;
}

function ClassificationResult({ result, onRetry }: { result: ClassificationResponse; onRetry: () => void }) {
  const developmentDummy = result.model_name === "acss-synthetic-dummy";
  return <section className="result-card" aria-live="polite"><div className="result-status"><span className="result-check"><Check size={18} /></span><div><p className="eyebrow">CLASSIFICATION COMPLETE</p><h2>Suggested category</h2></div></div>{developmentDummy && <p className="form-error" role="status">Development-only dummy: this prediction and confidence value are fictitious and are not validated for production.</p>}<div className="result-main"><div><span className="result-label">{result.label}</span><p className="muted">Returned by ACSS classification API</p></div><div className="confidence"><span>{developmentDummy ? "Fictitious development confidence" : "Confidence estimate"}</span><strong>{(result.confidence * 100).toFixed(1)}%</strong><div className="confidence-track"><span style={{ width: `${Math.max(0, Math.min(100, result.confidence * 100))}%` }} /></div><small>{developmentDummy ? "For development wiring only" : "Not necessarily calibrated"}</small></div></div><div className="result-footer"><span><b>Model</b> {result.model_name} · {result.model_version}</span><button className="button button-quiet" onClick={onRetry}><RotateCcw size={15} /> Retry</button></div></section>;
}
