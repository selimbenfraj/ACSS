import { useState } from "react";
import { NavLink, Outlet, useLocation } from "react-router-dom";
import { Activity, Bot, ChevronRight, LayoutDashboard, Menu, Settings, ShieldCheck, Ticket, X, BookOpen, AlertTriangle } from "lucide-react";

const navigation = [
  { to: "/", label: "Overview", icon: LayoutDashboard, end: true },
  { to: "/classification", label: "Classify ticket", icon: Bot },
  { to: "/tickets", label: "Ticket queue", icon: Ticket },
  { to: "/incidents", label: "Incidents", icon: AlertTriangle },
  { to: "/knowledge", label: "Knowledge base", icon: BookOpen },
  { to: "/predictions", label: "Prediction history", icon: Ticket },
  { to: "/monitoring", label: "Monitoring", icon: Activity },
  { to: "/system", label: "System health", icon: ShieldCheck },
];

const pageNames: Record<string, string> = {
  "/": "Overview", "/classification": "Classification", "/tickets": "Ticket queue", "/incidents": "Incidents", "/predictions": "Predictions",
  "/knowledge": "Knowledge base", "/monitoring": "Monitoring", "/system": "System health", "/settings": "Settings",
};

export function AppShell() {
  const [mobileOpen, setMobileOpen] = useState(false);
  const location = useLocation();
  const title = pageNames[location.pathname] ?? "ACSS";
  return <div className="app-shell">
    {mobileOpen && <button className="mobile-scrim" aria-label="Close navigation" onClick={() => setMobileOpen(false)} />}
    <aside className={`sidebar ${mobileOpen ? "sidebar-open" : ""}`}>
      <div className="brand"><div className="brand-mark"><Bot size={19} /></div><span>acss<span className="brand-dot">.</span></span><button className="mobile-close icon-button" onClick={() => setMobileOpen(false)} aria-label="Close navigation"><X size={19} /></button></div>
      <div className="workspace-label">WORKSPACE</div>
      <nav aria-label="Main navigation" className="side-nav">
        {navigation.map(({ to, label, icon: Icon, end }) => <NavLink key={to} to={to} end={end} onClick={() => setMobileOpen(false)} className={({ isActive }) => `nav-link ${isActive ? "nav-active" : ""}`}><Icon size={18} /><span>{label}</span>{label === "Monitoring" && <span className="nav-live-dot" />}</NavLink>)}
      </nav>
      <div className="sidebar-bottom"><div className="sidebar-note"><span className="note-icon"><ShieldCheck size={15} /></span><div><strong>Privacy first</strong><small>Ticket content is persisted</small></div></div><NavLink to="/settings" className={({ isActive }) => `nav-link settings-link ${location.pathname === "/settings" || isActive ? "nav-active" : ""}`} onClick={() => setMobileOpen(false)}><Settings size={18} /><span>Settings</span></NavLink><div className="sidebar-version">ACSS · Local workspace</div></div>
    </aside>
    <div className="main-column"><header className="topbar"><button className="mobile-menu icon-button" onClick={() => setMobileOpen(true)} aria-label="Open navigation"><Menu size={20} /></button><div className="breadcrumbs"><span>Workspace</span><ChevronRight size={14} /><strong>{title}</strong></div><div className="topbar-right"><StatusDot /><span>API connection is checked per page</span></div></header><main className="content"><Outlet /></main><footer className="footer"><span>ACSS · AI-assisted customer support operations</span><span>Monitoring values reflect backend aggregates</span></footer></div>
  </div>;
}

function StatusDot() { return <span className="topbar-dot" aria-hidden="true" />; }
