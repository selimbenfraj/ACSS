# ACSS Intelligence — Local Sandbox Workspace

## Start

From the repository root, in Windows PowerShell:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/start_demo.ps1 -FrontendPort 4174 -BackendPort 8011 -MlflowPort 5001
```

This starts an actual local MLflow Tracking Server at `http://127.0.0.1:5001`, Vite at `http://127.0.0.1:4174`, and a development-only FastAPI process at `http://127.0.0.1:8011`. MLflow uses a dedicated persistent SQLite database and artifact directory outside the repository at `D:\acss\ACSS-local-experiments\acss-showcase-mlflow`. It does not point to the existing `.mlflow` database, remote DagsHub, PostgreSQL, or Docker. Startup idempotently imports verified aggregate evidence from project documentation and creates a separate illustrative-target experiment. The Sandbox MLOps pages call a bounded read-only FastAPI endpoint; it accepts only this explicit loopback MLflow URI. Ticket workflows continue to use browser-local fixtures.

If a selected port is already occupied, the launcher stops with an error and leaves existing processes alone. Alternate ports can be supplied as parameters:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/start_demo.ps1 -FrontendPort 4175 -BackendPort 8012 -MlflowPort 5002
```

## Roles and pages

The top-right role selector previews Employee, Customer, Support Agent, and Administrator views. It is not authentication or an authorization mechanism.

- **Overview:** the requested 30-day synthetic executive KPI scenario, lane allocation, priority mix, and activity. All operational figures are explicitly illustrative.
- **Employee Portal / Customer Portal:** separate ticket lists and request forms. New requests are kept in browser-local demo state.
- **Agent Workspace / AI Copilot:** queue search/filter, scripted triage, prepared fixture response, visible source excerpts, editable reply, send simulation, and status changes.
- **Incident Intelligence / Alert Center:** scripted VPN and external payment spikes, lane-scoped related request, acknowledge and confirm actions.
- **Knowledge Base:** 20 seeded fictional documents. Citation IDs/excerpts match the fixture library. “Add simulated document” only lists the selected filename locally; it does not upload or index file contents.
- **Experiments:** experiment IDs, run IDs, metrics and run links retrieved from the actual local MLflow server. A connection failure is shown as unavailable; the page does not substitute cached values.
- **Model Registry:** the live Registry result. No models or aliases are created during showcase startup.
- **Model Monitoring / System Health:** explicitly synthetic telemetry, separate from API and model measurements.
- **System Health:** deterministic simulated telemetry.
- **Workspace Settings:** load five request fixtures, run either incident scenario, switch roles, and reset.

## Evidence labels

The eight executive KPI values and monitoring charts are illustrative synthetic values, not measured business outcomes. Imported MLflow runs contain only aggregate metrics and safe configuration metadata from cited reports. Their MLflow start time and duration describe the import activity, not original training. Chapter 29 remains validation-only: its test metrics are unavailable and its checkpoint is lost. Dataset license is unverified and redistribution remains unapproved. The script logs no raw ticket text, model packages, or checkpoint artifacts. The scripted response provider is `acss-scripted-demo-rag-v1`; it is not live Mistral inference. Unsupported ticket text receives no fabricated grounded answer.

The seven experiments are `acss_ticket_classification`, `acss_sentiment_analysis`, `acss_rag_retrieval`, `acss_llm_generation`, `acss_anomaly_detection`, `acss_incident_correlation`, and `acss_performance_targets`. Historical import runs have stable `acss.import.key` tags and are not duplicates on repeat startup. Targets use the separate metric `target_f1` and tags `evaluation_type=illustrative`, `data_origin=synthetic`, `measured=false`, and `production_approved=false`.

The development API's `/ready` endpoint only confirms its development classifier loaded; that classifier is a dummy and is **not** a validated model. It is not used by the demo UI.

## Reset

Choose **Administrator → Workspace Settings → Reset sandbox workspace**, or open the local URL with the reset query from a PowerShell window:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/reset_demo.ps1
```

The reset link clears only the `acss_demo_release_v1` key in the browser profile where it is opened. It never resets the API SQLite files, MLflow database/artifacts, user data, models, Docker volumes, or source files.

To stop only the three processes recorded by this launcher, run `powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/stop_demo.ps1`. It verifies each process command line before stopping it and preserves the MLflow store, demo SQLite files, and logs.

## Recording sequence

1. Show Overview and its demo-data banner.
2. Employee Portal: submit or load the corporate VPN fixture.
3. Agent Workspace: run the scripted triage, inspect both source cards, generate the prepared answer, edit if desired, send, then set the ticket to Resolved.
4. Customer Portal: load duplicate payment, inspect its customer-only sources, draft and send a reviewed reply.
5. Incident Intelligence: simulate VPN; show the spike, suggested related ticket, acknowledge and confirm. Use Payment scenario to show customer-only isolation.
6. Experiments: open the real MLflow UI, compare the cited classification and synthetic retrieval/anomaly runs, and inspect evidence artifacts.
7. Model Registry: confirm the actual empty/available Registry response; do not imply a champion exists.
8. Return to the executive dashboard. Reset the Sandbox Workspace before a second take.

## Current limitations

Ticket operations are browser-local rather than persisted through the API. Role selection is not a security boundary. Document upload is not implemented by this workspace. Incident detection, classification, response generation, executive figures, and telemetry remain synthetic or scripted; they do not represent new evaluations or production behavior. The MLflow UI and imported aggregate runs are real local MLflow records, but no executable model is registered and no production champion is available from this setup.
