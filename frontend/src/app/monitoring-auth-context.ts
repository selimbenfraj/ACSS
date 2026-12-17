import { createContext } from "react";

export interface MonitoringAuthValue {
  hasKey: boolean;
  setKey: (key: string) => void;
  clearKey: () => void;
}

export const MonitoringAuthContext = createContext<MonitoringAuthValue | null>(null);
