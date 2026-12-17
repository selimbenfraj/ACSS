import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState, type FormEvent } from "react";
import { ApiError, apiClient } from "../../services/apiClient";
import type { KnowledgeScope } from "../../types/api";
import { PageHeader } from "../../components/ui/PageHeader";

const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;

export function KnowledgePage() {
  const client = useQueryClient();
  const [file, setFile] = useState<File | null>(null);
  const [title, setTitle] = useState("");
  const [scope, setScope] = useState<KnowledgeScope>("INTERNAL_IT");
  const [language, setLanguage] = useState("en");
  const [sharedApproval, setSharedApproval] = useState("");
  const [message, setMessage] = useState("");
  const documents = useQuery({ queryKey: ["knowledge-documents"], queryFn: ({ signal }) => apiClient.knowledgeDocuments(signal) });
  const upload = useMutation({
    mutationFn: () => {
      if (!file) throw new Error("Choose a supported document");
      if (file.size > MAX_UPLOAD_BYTES) throw new Error("Maximum upload size is 10 MiB");
      return apiClient.uploadKnowledgeDocument(file, {
        title: title.trim(), visibility_scope: scope, language: language || undefined,
        shared_approval_ref: scope === "SHARED_APPROVED" ? sharedApproval.trim() : undefined,
      });
    },
    onSuccess: async (document) => {
      setMessage(`Document registered as version ${document.version}. It is still a draft.`);
      setFile(null); setTitle("");
      await client.invalidateQueries({ queryKey: ["knowledge-documents"] });
    },
  });
  const action = useMutation({
    mutationFn: ({ id, kind }: { id: string; kind: "ingest" | "approve" | "retire" }) => apiClient.knowledgeAction(id, kind),
    onSuccess: async (document) => {
      setMessage(`${document.title}: ingestion ${document.ingestion_status}, publication ${document.publication_status}.`);
      await client.invalidateQueries({ queryKey: ["knowledge-documents"] });
    },
  });
  const submit = (event: FormEvent<HTMLFormElement>) => { event.preventDefault(); if (file && title.trim()) upload.mutate(); };
  const safeError = (error: unknown) => error instanceof ApiError
    ? error.status === 503 ? "Knowledge storage or a required local parser is unavailable." : "The knowledge request was rejected. Check the document format and metadata."
    : error instanceof Error ? error.message : "The request could not be completed.";

  return <>
    <PageHeader eyebrow="ENTERPRISE KNOWLEDGE" title="Knowledge base" description="Register internal, customer, or explicitly approved shared guidance. New documents remain unpublished until ingestion and review." />
    <section className="card"><div className="card-heading"><div><h2>Add a knowledge document</h2><p>PDF, DOCX, UTF-8 TXT, or Markdown; maximum 10 MiB. Document content is not shown in this dashboard.</p></div></div>
      <form className="ticket-form" onSubmit={submit}>
        <label className="field-label" htmlFor="kb-title">Document title</label><input id="kb-title" value={title} maxLength={300} onChange={(event) => setTitle(event.target.value)} required />
        <label className="field-label" htmlFor="kb-scope">Visibility</label><select id="kb-scope" value={scope} onChange={(event) => setScope(event.target.value as KnowledgeScope)}><option value="INTERNAL_IT">Internal IT only</option><option value="EXTERNAL_CUSTOMER">External customer only</option><option value="SHARED_APPROVED">Shared (approval reference required)</option></select>
        {scope === "SHARED_APPROVED" && <><label className="field-label" htmlFor="kb-approval">Approval reference</label><input id="kb-approval" value={sharedApproval} maxLength={128} onChange={(event) => setSharedApproval(event.target.value)} required /></>}
        <label className="field-label" htmlFor="kb-language">Language</label><select id="kb-language" value={language} onChange={(event) => setLanguage(event.target.value)}><option value="en">English</option><option value="fr">French</option><option value="ar">Arabic</option><option value="">Unknown</option></select>
        <label className="field-label" htmlFor="kb-file">Document file</label><input id="kb-file" type="file" accept=".pdf,.docx,.txt,.md" onChange={(event) => setFile(event.target.files?.[0] ?? null)} required />
        {(upload.isError || action.isError) && <p role="alert" className="form-error">{safeError(upload.error ?? action.error)}</p>}
        {message && <p role="status">{message}</p>}
        <button className="button button-primary" disabled={!file || upload.isPending}>{upload.isPending ? "Uploading…" : "Register as draft"}</button>
      </form>
    </section>
    <section className="card"><div className="card-heading"><div><h2>Registered documents</h2><p>{documents.data?.total ?? 0} documents</p></div></div>
      {documents.isPending && <p role="status">Loading knowledge metadata…</p>}
      {documents.isError && <p role="alert" className="form-error">{safeError(documents.error)}</p>}
      {documents.data?.items.length === 0 && <p className="muted">No knowledge documents have been registered.</p>}
      <ul className="ticket-list">{documents.data?.items.map((doc) => <li key={doc.row_id} className="knowledge-row"><div><strong>{doc.title} · v{doc.version}</strong><span>{doc.visibility_scope.replaceAll("_", " ")} · {doc.publication_status} · {doc.chunk_count} chunks · dense index {doc.dense_index_status}</span></div><div className="knowledge-actions"><button className="button button-quiet" disabled={action.isPending} onClick={() => action.mutate({ id: doc.row_id, kind: "ingest" })}>Ingest / reindex</button>{doc.publication_status !== "APPROVED" && <button className="button button-primary" disabled={action.isPending || doc.ingestion_status !== "SUCCEEDED"} onClick={() => action.mutate({ id: doc.row_id, kind: "approve" })}>Approve for retrieval</button>}{doc.active && <button className="button button-quiet" disabled={action.isPending} onClick={() => action.mutate({ id: doc.row_id, kind: "retire" })}>Retire</button>}</div></li>)}</ul>
      <p className="muted">Current retrieval works with the local sparse index. Multilingual dense embeddings and generated drafts remain unavailable until their local providers are installed and configured.</p>
    </section>
  </>;
}
