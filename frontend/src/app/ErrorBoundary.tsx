import { Component, type ErrorInfo, type ReactNode } from "react";
import { AlertTriangle } from "lucide-react";

interface Props { children: ReactNode }
interface State { failed: boolean }

export class ErrorBoundary extends Component<Props, State> {
  state: State = { failed: false };
  static getDerivedStateFromError(): State { return { failed: true }; }
  componentDidCatch(error: Error, info: ErrorInfo): void {
    // Deliberately consume no diagnostic payload so ticket data cannot reach logs.
    void error;
    void info;
  }
  render() {
    if (this.state.failed) return <main className="fatal-error"><AlertTriangle size={28} /><h1>Something went wrong</h1><p>The dashboard could not display this page. Reload to try again.</p><button className="button button-primary" onClick={() => window.location.reload()}>Reload dashboard</button></main>;
    return this.props.children;
  }
}
