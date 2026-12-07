import clsx from "clsx";
import { useEffect, useRef } from "react";
import type { PointerEvent as ReactPointerEvent } from "react";
import { CENTER } from "../../lib/rcSticks";
import type { StickPos } from "../../lib/rcSticks";

export interface VirtualStickProps {
  label: string;
  axisLabels: { up: string; down: string; left: string; right: string };
  /** Drawn knob position (pointer and keys merged by the parent). */
  value: StickPos;
  /** Pointer-driven position only. */
  onChange: (p: StickPos) => void;
  disabled?: boolean;
  /** Shown over the base when disabled. */
  disabledReason?: string;
}

/** The knob centre travels this fraction of the base width from the middle (knob is 36% wide). */
const TRAVEL = 0.32;

function finite(v: number): number {
  return Number.isFinite(v) ? Math.max(-1, Math.min(1, v)) : 0;
}

export function VirtualStick({
  label,
  axisLabels,
  value,
  onChange,
  disabled = false,
  disabledReason,
}: VirtualStickProps) {
  const baseRef = useRef<HTMLDivElement>(null);
  const activeId = useRef<number | null>(null);

  const release = () => {
    if (activeId.current === null) return;
    activeId.current = null;
    onChange(CENTER);
  };

  // A stick disabled while held lets go.
  useEffect(() => {
    if (disabled) release();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [disabled]);

  const report = (e: ReactPointerEvent<HTMLDivElement>) => {
    const el = baseRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const travel = rect.width * TRAVEL;
    if (!(travel > 0)) {
      onChange(CENTER);
      return;
    }
    let x = (e.clientX - (rect.left + rect.width / 2)) / travel;
    let y = -(e.clientY - (rect.top + rect.height / 2)) / travel;
    x = Number.isFinite(x) ? x : 0;
    y = Number.isFinite(y) ? y : 0;
    const len = Math.hypot(x, y);
    if (len > 1) {
      x /= len;
      y /= len;
    }
    onChange({ x: finite(x), y: finite(y) });
  };

  const onDown = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (disabled || activeId.current !== null) return;
    if (e.pointerType === "mouse" && e.button !== 0) return;
    activeId.current = e.pointerId;
    e.currentTarget.setPointerCapture(e.pointerId);
    e.preventDefault();
    report(e);
  };

  const onMove = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (disabled || e.pointerId !== activeId.current) return;
    if (e.pointerType === "mouse" && e.buttons === 0) {
      release();
      return;
    }
    report(e);
  };

  const onEnd = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (e.pointerId !== activeId.current) return;
    release();
  };

  const kx = finite(value.x);
  const ky = finite(value.y);
  const rim = "pointer-events-none absolute text-[10px] font-medium text-muted";

  return (
    <div
      ref={baseRef}
      role="group"
      aria-label={label}
      aria-disabled={disabled || undefined}
      onContextMenu={(e) => e.preventDefault()}
      onPointerDown={onDown}
      onPointerMove={onMove}
      onPointerUp={onEnd}
      onPointerCancel={onEnd}
      onLostPointerCapture={onEnd}
      style={{ touchAction: "none" }}
      className={clsx(
        "relative aspect-square w-[min(38vw,160px)] select-none rounded-full border border-border-strong bg-surface shadow-[inset_0_1px_3px_rgb(0_0_0/0.14)] lg:w-[140px]",
        disabled ? "opacity-50" : "cursor-grab active:cursor-grabbing",
      )}
    >
      {/* dead-zone cross */}
      <div className="pointer-events-none absolute left-1/2 top-[12%] h-[76%] w-px -translate-x-1/2 bg-border" />
      <div className="pointer-events-none absolute left-[12%] top-1/2 h-px w-[76%] -translate-y-1/2 bg-border" />
      <span className={clsx(rim, "left-1/2 top-1 -translate-x-1/2")}>{axisLabels.up}</span>
      <span className={clsx(rim, "bottom-1 left-1/2 -translate-x-1/2")}>{axisLabels.down}</span>
      <span className={clsx(rim, "left-1.5 top-1/2 -translate-y-1/2")}>{axisLabels.left}</span>
      <span className={clsx(rim, "right-1.5 top-1/2 -translate-y-1/2")}>{axisLabels.right}</span>
      <div
        className="pointer-events-none absolute h-[36%] w-[36%] -translate-x-1/2 -translate-y-1/2 rounded-full border border-border-strong bg-raised shadow-[0_2px_4px_rgb(0_0_0/0.2)]"
        style={{
          left: `${50 + kx * TRAVEL * 100}%`,
          top: `${50 - ky * TRAVEL * 100}%`,
        }}
      />
      {disabled && disabledReason && (
        <div className="pointer-events-none absolute inset-0 flex items-center justify-center rounded-full bg-canvas/70 px-6 text-center text-[11px] leading-tight text-secondary">
          {disabledReason}
        </div>
      )}
    </div>
  );
}
