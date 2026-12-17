import { AppRouter } from "./app/router";
import { DemoApp } from "./demo/DemoApp";

export default function App() {
  if (import.meta.env.VITE_ACSS_DEMO_MODE === "true") return <DemoApp />;
  return <AppRouter />;
}
