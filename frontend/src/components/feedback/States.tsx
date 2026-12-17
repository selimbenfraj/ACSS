import type { ReactNode } from "react";
import { AlertCircle, LoaderCircle, type LucideIcon } from "lucide-react";

export function LoadingState({ label = "Loading data" }: { label?: string }) {
  return <div className="loading-state" role="status" aria-label={label}><LoaderCircle className="spin" size={18} />{label}</div>;
}

export function EmptyState({ title, description, icon: Icon }: { title: string; description: string; icon?: LucideIcon }) {
  const DisplayIcon = Icon ?? AlertCircle;
  return <div className="empty-state"><span className="empty-icon"><DisplayIcon size={20} /></span><h3>{title}</h3><p>{description}</p></div>;
}

export function ErrorState({ title = "Data unavailable", detail, action }: { title?: string; detail: string; action?: ReactNode }) {
  return <div className="error-state" role="alert"><AlertCircle size={19} /><div><strong>{title}</strong><p>{detail}</p>{action}</div></div>;
}
