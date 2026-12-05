import { useRef, useState } from "react";
import { ArrowDown, ArrowLeft, ArrowRight, ArrowUp, LocateFixed } from "lucide-react";
import { Button } from "../common/Button";

export interface GimbalPadProps {
  running: boolean;
  reportedPitchDeg?: number;
  reportedYawDeg?: number;
  onLook: (pitchDeg: number, yawDeg: number) => void;
  compact?: boolean;
}

const clampPitch = (v: number) => Math.max(-90, Math.min(45, v));
const clampYaw = (v: number) => Math.max(-160, Math.min(160, v));
const isNum = (v: number | undefined): v is number => typeof v === "number" && Number.isFinite(v);

export function GimbalPad({ running, reportedPitchDeg, reportedYawDeg, onLook, compact = false }: GimbalPadProps) {
  const [local, setLocal] = useState({ pitch: -15, yaw: 0 });
  // Reported value last seen; while it is unchanged after a nudge, the local value wins.
  const seen = useRef<{ pitch?: number; yaw?: number }>({});
  const [useLocal, setUseLocal] = useState({ pitch: true, yaw: true });

  const rp = isNum(reportedPitchDeg) ? reportedPitchDeg : undefined;
  const ry = isNum(reportedYawDeg) ? reportedYawDeg : undefined;
  let nextUse = useLocal;
  if (rp !== seen.current.pitch) {
    seen.current.pitch = rp;
    if (useLocal.pitch) nextUse = { ...nextUse, pitch: false };
  }
  if (ry !== seen.current.yaw) {
    seen.current.yaw = ry;
    if (useLocal.yaw) nextUse = { ...nextUse, yaw: false };
  }
  if (nextUse !== useLocal) setUseLocal(nextUse);

  const pitch = Math.round(rp !== undefined && !nextUse.pitch ? rp : local.pitch);
  const yaw = Math.round(ry !== undefined && !nextUse.yaw ? ry : local.yaw);

  const look = (np: number, ny: number) => {
    setLocal({ pitch: np, yaw: ny });
    setUseLocal({ pitch: true, yaw: true });
    onLook(np, ny);
  };
  const nudge = (dp: number, dy: number) => look(clampPitch(pitch + dp), clampYaw(yaw + dy));

  return (
    <div className="flex flex-wrap items-center justify-between gap-2 rounded-[8px] border border-border bg-surface px-3 py-2.5">
      <span className="font-mono text-[12.5px] text-secondary tabular-nums">
        {pitch}° pitch · {yaw}° pan
      </span>
      <div className={`flex flex-wrap items-center gap-1.5 ${compact ? "justify-start" : ""}`}>
        <Button size="sm" variant="secondary" disabled={!running} onClick={() => nudge(15, 0)} aria-label="Pitch gimbal up">
          <ArrowUp size={14} /> Up
        </Button>
        <Button size="sm" variant="secondary" disabled={!running} onClick={() => nudge(-15, 0)} aria-label="Pitch gimbal down">
          <ArrowDown size={14} /> Down
        </Button>
        <Button size="sm" variant="secondary" disabled={!running} onClick={() => nudge(0, -25)} aria-label="Pan gimbal left">
          <ArrowLeft size={14} /> Left
        </Button>
        <Button size="sm" variant="secondary" disabled={!running} onClick={() => nudge(0, 25)} aria-label="Pan gimbal right">
          Right <ArrowRight size={14} />
        </Button>
        <Button size="sm" variant="secondary" disabled={!running} onClick={() => look(-90, 0)}>
          Look Down
        </Button>
        <Button size="sm" variant="secondary" disabled={!running} onClick={() => look(-15, 0)}>
          <LocateFixed size={14} /> Center
        </Button>
      </div>
    </div>
  );
}
