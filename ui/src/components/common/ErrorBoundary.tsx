import { Component, type ReactNode } from "react";

interface Props {
  children: ReactNode;
}

interface State {
  error: Error | null;
}

/** Last-resort boundary so a render error shows a recovery panel, never a black screen. */
export class ErrorBoundary extends Component<Props, State> {
  state: State = { error: null };

  static getDerivedStateFromError(error: Error): State {
    return { error };
  }

  componentDidCatch(error: Error) {
    console.error("HORUS Studio render error:", error);
  }

  render() {
    if (this.state.error) {
      return (
        <div className="flex min-h-screen items-center justify-center bg-canvas p-6 text-primary">
          <div className="w-full max-w-md rounded-[10px] border border-border bg-surface p-7">
            <h1 className="text-[18px] font-semibold tracking-tight text-primary">Something went wrong</h1>
            <p className="mt-1.5 text-[14px] text-secondary">
              HORUS Studio hit an unexpected error. Your session on the drone board is unaffected.
            </p>
            <pre className="mt-3 max-h-32 overflow-auto rounded-[6px] bg-canvas p-2 font-mono text-[11px] text-danger">
              {this.state.error.message}
            </pre>
            <button
              type="button"
              onClick={() => window.location.reload()}
              className="mt-4 inline-flex cursor-pointer items-center rounded-[8px] bg-accent px-3.5 py-2 text-[13px] font-medium text-on-accent"
            >
              Reload Studio
            </button>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}
