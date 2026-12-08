import { CheckCircle2, Circle, Loader2, WifiOff } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { Button } from "./Button";

/** Seconds since this screen mounted (it mounts when the gate becomes true). */
function useElapsedSeconds(): number {
  const [seconds, setSeconds] = useState(0);
  useEffect(() => {
    const timer = window.setInterval(() => setSeconds((v) => v + 1), 1000);
    return () => window.clearInterval(timer);
  }, []);
  return seconds;
}

const LANDING_STEPS = [
  "Connect to the Studio service",
  "Load scenes, AI setup and session state",
  "Ready",
] as const;

const LANDING_PROGRESS = [35, 72, 100] as const;

const LANDING_PHASE_TEXT: Array<{ label: string; detail: string }> = [
  {
    label: "Connecting",
    detail: "Reaching the Studio service on this computer.",
  },
  {
    label: "Loading studio",
    detail: "Fetching scenes, AI configuration and session state.",
  },
  {
    label: "Ready",
    detail: "Opening HORUS Studio.",
  },
];

/**
 * Startup landing screen shown until the first live connection and studio
 * status load. Phase 0 = connecting, 1 = loading status, 2 = ready.
 */
export function LandingScreen({
  phase,
  onUseDifferentToken,
}: {
  phase: number;
  onUseDifferentToken: () => void;
}) {
  const elapsed = useElapsedSeconds();
  const clampedPhase = Math.min(2, Math.max(0, phase));
  const phaseText = LANDING_PHASE_TEXT[clampedPhase];

  // Ease the bar toward the current phase target, with a time-based floor so
  // it keeps creeping smoothly even if a phase stalls (for example a slow
  // first connection on a repeat visit): it never sits frozen at 35%.
  const [displayedProgress, setDisplayedProgress] = useState(0);
  const phaseRef = useRef(clampedPhase);
  phaseRef.current = clampedPhase;
  const startedAtRef = useRef(performance.now());
  useEffect(() => {
    const timer = window.setInterval(() => {
      const phase = phaseRef.current;
      const elapsedMs = performance.now() - startedAtRef.current;
      const timeFloor = Math.min(88, (elapsedMs / 2600) * 88);
      const target = phase === 2 ? 100 : Math.max(LANDING_PROGRESS[phase], timeFloor);
      setDisplayedProgress((v) => {
        if (v >= target) return target;
        const step = Math.max(1, Math.round((target - v) * 0.08));
        return Math.min(target, v + step);
      });
    }, 40);
    return () => window.clearInterval(timer);
  }, []);
  const progress = Math.round(displayedProgress);

  return (
    <div className="horus-landing-in flex min-h-screen items-center justify-center bg-canvas p-6 text-primary">
      <div className="flex w-full max-w-sm flex-col items-center text-center">
        <div className="relative h-24 w-24">
          <svg
            className="horus-landing-ring absolute inset-0 h-full w-full"
            viewBox="0 0 100 100"
            fill="none"
            aria-hidden="true"
          >
            <circle
              cx="50"
              cy="50"
              r="47"
              stroke="rgb(var(--ch-border-strong))"
              strokeWidth="2"
              strokeDasharray="4 7"
            />
          </svg>
          <img
            src="/icon.svg"
            alt=""
            className="horus-landing-breathe absolute inset-0 m-auto h-16 w-16 rounded-panel"
          />
        </div>

        <h1 className="mt-5 text-[22px] font-semibold tracking-tight">HORUS Studio</h1>
        <p className="mt-1.5 text-[13.5px] text-secondary">{phaseText.detail}</p>

        <div className="mt-7 h-2 w-full overflow-hidden rounded-full bg-hover">
          <div
            className="relative h-full overflow-hidden rounded-full bg-accent"
            style={{ width: `${progress}%` }}
            role="progressbar"
            aria-valuenow={progress}
            aria-valuemin={0}
            aria-valuemax={100}
            aria-label={phaseText.label}
          >
            <div className="horus-landing-shine absolute inset-y-0 w-1/3 bg-white/25" />
          </div>
        </div>
        <div className="mt-2 flex w-full items-center justify-between text-[12px] text-muted tabular-nums">
          <span>{phaseText.label}</span>
          <span>{progress}%</span>
        </div>

        <div className="mt-6 w-full space-y-2.5 text-left">
          {LANDING_STEPS.map((step, i) => {
            const done = i < clampedPhase;
            const current = i === clampedPhase;
            return (
              <div key={step} className="flex items-center gap-2.5 text-[13px]">
                {done ? (
                  <CheckCircle2 size={16} className="shrink-0 text-success" />
                ) : current ? (
                  <Loader2 size={16} className="shrink-0 animate-spin text-accent" />
                ) : (
                  <Circle size={16} className="shrink-0 text-muted" />
                )}
                <span className={done || current ? "text-primary" : "text-muted"}>{step}</span>
              </div>
            );
          })}
        </div>

        {elapsed >= 5 && clampedPhase === 0 && (
          <p className="mt-6 text-[12.5px] leading-relaxed text-muted">
            Still connecting ({elapsed}s). Make sure `horus` is running in your terminal, then
            this screen will continue on its own.
          </p>
        )}

        <Button variant="ghost" size="sm" className="mt-8" onClick={onUseDifferentToken}>
          Use a different token
        </Button>
      </div>
    </div>
  );
}

/**
 * Full-screen replacement for the old disconnected banner: shown when the
 * live connection drops after having been connected. Reconnect is automatic
 * (the SSE subscription retries); the buttons are escape hatches.
 */
export function ConnectionLostScreen({
  onUseDifferentToken,
}: {
  onUseDifferentToken: () => void;
}) {
  const elapsed = useElapsedSeconds();

  return (
    <div className="flex min-h-screen items-center justify-center bg-canvas p-6 text-primary">
      <div className="flex w-full max-w-sm flex-col items-center text-center">
        <div className="flex h-16 w-16 items-center justify-center rounded-full bg-hover text-accent">
          <WifiOff size={28} strokeWidth={1.7} />
        </div>

        <h1 className="mt-5 text-[22px] font-semibold tracking-tight">Connection lost</h1>
        <p className="mt-2 text-[13.5px] leading-relaxed text-secondary">
          HORUS Studio lost its connection to the Studio service. Commands cannot be sent until
          it returns. If the service stopped, start it again with `horus` in your terminal.
        </p>

        <div className="mt-6 flex items-center gap-2 text-[13px] text-secondary">
          <span className="flex items-center gap-1" aria-hidden="true">
            <span className="horus-reconnect-dot h-1.5 w-1.5 rounded-full bg-accent" />
            <span
              className="horus-reconnect-dot h-1.5 w-1.5 rounded-full bg-accent"
              style={{ animationDelay: "0.2s" }}
            />
            <span
              className="horus-reconnect-dot h-1.5 w-1.5 rounded-full bg-accent"
              style={{ animationDelay: "0.4s" }}
            />
          </span>
          <span>
            Reconnecting automatically{elapsed >= 2 ? ` (${elapsed}s)` : ""}
          </span>
        </div>

        <div className="mt-8 flex flex-wrap items-center justify-center gap-2.5">
          <Button onClick={() => window.location.reload()}>Try again now</Button>
          <Button variant="ghost" onClick={onUseDifferentToken}>
            Use a different token
          </Button>
        </div>
      </div>
    </div>
  );
}
