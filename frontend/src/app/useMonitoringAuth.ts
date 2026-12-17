import { useContext } from "react";
import { MonitoringAuthContext, type MonitoringAuthValue } from "./monitoring-auth-context";

export function useMonitoringAuth(): MonitoringAuthValue {
  const context = useContext(MonitoringAuthContext);
  if (!context) throw new Error("MonitoringAuthProvider is missing");
  return context;
}
