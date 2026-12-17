import { Ticket } from "lucide-react";
import { EmptyState } from "../../components/feedback/States";
import { PageHeader } from "../../components/ui/PageHeader";

export function PredictionsPage() {
  return <><PageHeader eyebrow="PREDICTION RECORDS" title="Prediction history" description="Individual prediction history is not available from the current backend." /><section className="card history-unavailable"><EmptyState icon={Ticket} title="History endpoint not implemented" description="The backend exposes aggregate prediction counts and minute-level totals only. ACSS does not provide a supported endpoint for searching or browsing individual predictions, so this page does not show fabricated records." /><div className="history-privacy"><span className="privacy-label">Ticket contents are not retained</span></div></section></>;
}
