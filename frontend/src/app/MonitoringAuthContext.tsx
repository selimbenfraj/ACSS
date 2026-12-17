import { useMemo, useState, type ReactNode } from "react";
import { setMonitoringKey } from "../services/apiClient";
import { queryClient } from "./queryClient";
import { MonitoringAuthContext } from "./monitoring-auth-context";

interface MonitoringAuthValue {
  hasKey: boolean;
  setKey: (key: string) => void;
  clearKey: () => void;
}

export function MonitoringAuthProvider({ children }: { children: ReactNode }) {
  const [key, updateKey] = useState("");
  const value = useMemo<MonitoringAuthValue>(() => ({
    hasKey: Boolean(key),
    setKey(nextKey: string) {
      updateKey(nextKey.trim());
      setMonitoringKey(nextKey.trim() || undefined);
      void queryClient.invalidateQueries({ queryKey: ["monitoring"] });
    },
    clearKey() {
      updateKey("");
      setMonitoringKey(undefined);
      void queryClient.invalidateQueries({ queryKey: ["monitoring"] });
    },
  }), [key]);
  return <MonitoringAuthContext.Provider value={value}>{children}</MonitoringAuthContext.Provider>;
}
