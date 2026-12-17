import { Navigate, Route, Routes } from "react-router-dom";
import { AppShell } from "../components/layout/AppShell";
import { ClassificationPage } from "../features/classification/ClassificationPage";
import { DashboardPage } from "../features/dashboard/DashboardPage";
import { MonitoringPage } from "../features/monitoring/MonitoringPage";
import { PredictionsPage } from "../features/predictions/PredictionsPage";
import { SettingsPage } from "../features/settings/SettingsPage";
import { SystemHealthPage } from "../features/system/SystemHealthPage";
import { TicketsPage } from "../features/tickets/TicketsPage";
import { KnowledgePage } from "../features/knowledge/KnowledgePage";
import { IncidentsPage } from "../features/incidents/IncidentsPage";

export function AppRouter() {
  return <Routes><Route element={<AppShell />}><Route index element={<DashboardPage />} /><Route path="classification" element={<ClassificationPage />} /><Route path="tickets" element={<TicketsPage />} /><Route path="incidents" element={<IncidentsPage />} /><Route path="knowledge" element={<KnowledgePage />} /><Route path="predictions" element={<PredictionsPage />} /><Route path="monitoring" element={<MonitoringPage />} /><Route path="system" element={<SystemHealthPage />} /><Route path="settings" element={<SettingsPage />} /><Route path="*" element={<Navigate to="/" replace />} /></Route></Routes>;
}
