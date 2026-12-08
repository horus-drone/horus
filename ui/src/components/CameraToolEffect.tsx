import { MoveRight, Ruler, ZoomIn } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import type { CameraEffect, NormPoint } from "../lib/toolViz";
import { TOOL_ICONS, useAiViewUrl } from "./ToolCallCard";

export interface ImageRectPct {
  x: number;
  y: number;
  width: number;
  height: number;
}

interface Props {
  effect: CameraEffect | null;
  /** Where the camera picture sits inside the stage (percent), letterbox included. */
  rect?: ImageRectPct;
  token?: string;
}

function PointMarker({ point }: { point: NormPoint }) {
  return (
    <div
      className="pointer-events-none absolute z-10 -translate-x-1/2 -translate-y-1/2"
      style={{ left: `${point.x * 100}%`, top: `${point.y * 100}%` }}
    >
      <span className="relative block h-6 w-6">
        <span className="absolute inset-0 rounded-full border-2 border-white shadow-[0_0_0_1.5px_rgba(0,0,0,0.6)]" />
        <span className="absolute left-1/2 top-1/2 h-1.5 w-1.5 -translate-x-1/2 -translate-y-1/2 rounded-full bg-white shadow-[0_0_0_1px_rgba(0,0,0,0.6)]" />
      </span>
    </div>
  );
}

/** Small ring endpoint for a measure line (quieter than the zoom point marker). */
function MeasureEndpoint({ point }: { point: NormPoint }) {
  return (
    <div
      className="pointer-events-none absolute z-10 -translate-x-1/2 -translate-y-1/2"
      style={{ left: `${point.x * 100}%`, top: `${point.y * 100}%` }}
    >
      <span className="relative block h-4 w-4">
        <span className="absolute inset-0 rounded-full border-2 border-white bg-black/25 shadow-[0_0_0_1px_rgba(0,0,0,0.55),0_1px_4px_rgba(0,0,0,0.45)]" />
        <span className="absolute left-1/2 top-1/2 h-1 w-1 -translate-x-1/2 -translate-y-1/2 rounded-full bg-white" />
      </span>
    </div>
  );
}

function CornerBrackets({ inset = "8%" }: { inset?: string }) {
  const corner = "absolute h-[22%] w-[22%] max-h-14 max-w-14 border-white";
  return (
    <div className="horus-bracket-in pointer-events-none absolute" style={{ inset }}>
      <span className={`${corner} left-0 top-0 border-l-[3px] border-t-[3px] rounded-tl-[4px]`} />
      <span className={`${corner} right-0 top-0 border-r-[3px] border-t-[3px] rounded-tr-[4px]`} />
      <span className={`${corner} bottom-0 left-0 border-b-[3px] border-l-[3px] rounded-bl-[4px]`} />
      <span className={`${corner} bottom-0 right-0 border-b-[3px] border-r-[3px] rounded-br-[4px]`} />
    </div>
  );
}

/**
 * One transient visualisation of the newest AI tool call on the live camera
 * picture: a shutter flash for screenshots, a ring for zoom, crosshairs and a
 * dashed line for measuring, a sweep for scans, and a labelled chip for flight
 * moves and locks. Lock-family calls are chip-only here: their box is in
 * returned-image coordinates and the live view moves on (the gimbal aims after
 * an accepted lock), so drawing it on the stream would float off the target;
 * the board's own marks on the streamed frames already show the live lock.
 * Plays once per call, then fades away.
 */
const MEASURE_MIN_DISPLAY_MS = 2000;

export function CameraToolEffect({ effect, rect, token = "" }: Props) {
  const [shown, setShown] = useState<CameraEffect | null>(null);
  const shownRef = useRef<CameraEffect | null>(null);
  const queueRef = useRef<CameraEffect[]>([]);
  const timerRef = useRef<number | null>(null);
  const playedKeyRef = useRef<string>(effect?.key ?? "");
  const effectKey = effect?.key ?? "";
  const { url: zoomUrl } = useAiViewUrl(token, shown?.kind === "zoom" ? shown.viewId : undefined);

  const clearTimer = () => {
    if (timerRef.current != null) {
      window.clearTimeout(timerRef.current);
      timerRef.current = null;
    }
  };

  const showEffect = (eff: CameraEffect) => {
    clearTimer();
    shownRef.current = eff;
    setShown(eff);
    const finish = () => {
      timerRef.current = null;
      const next = queueRef.current.shift();
      if (next) {
        showEffect(next);
      } else {
        shownRef.current = null;
        setShown(null);
      }
    };
    if (eff.kind === "measure") {
      // Each measurement stays up at least MEASURE_MIN_DISPLAY_MS, even when
      // the next tool call is already queued behind it; with nothing queued
      // it gets its full duration.
      timerRef.current = window.setTimeout(() => {
        if (queueRef.current.length > 0) {
          finish();
        } else {
          timerRef.current = window.setTimeout(finish, Math.max(0, eff.durationMs - MEASURE_MIN_DISPLAY_MS));
        }
      }, MEASURE_MIN_DISPLAY_MS);
    } else if (eff.kind === "lookAround" && eff.phase === "start") {
      // The 360 capture runs for seconds: keep the spinner up until the done
      // effect replaces it (with a safety cap if no result ever arrives).
      timerRef.current = window.setTimeout(finish, 60000);
    } else {
      timerRef.current = window.setTimeout(finish, eff.durationMs);
    }
  };

  useEffect(() => {
    if (!effect || effect.key === playedKeyRef.current) return;
    playedKeyRef.current = effect.key;
    const current = shownRef.current;
    // A measure whose picture just landed gets a new key (views count); that
    // is the same measurement, not a new one to queue behind itself.
    const baseKey = effect.key.split(":")[0];
    if (
      effect.kind === "measure" &&
      current &&
      (current.key.split(":")[0] === baseKey || queueRef.current.some((q) => q.key.split(":")[0] === baseKey))
    ) {
      return;
    }
    // Measures queue behind whatever is showing (and everything queues behind
    // a showing measure until its minimum display time), so no measurement is
    // hidden instantly by the next call. Other effects preempt as before.
    if (current && (current.kind === "measure" || effect.kind === "measure")) {
      if (queueRef.current.length < 12) queueRef.current.push(effect);
      return;
    }
    queueRef.current = [];
    showEffect(effect);
    // effectKey is the trigger; the object identity changes on every event.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [effectKey]);

  useEffect(() => clearTimer, []);

  if (!shown) return null;
  const Icon = TOOL_ICONS[shown.icon] ?? TOOL_ICONS.wrench;
  const r = rect ?? { x: 0, y: 0, width: 100, height: 100 };
  const firstPoint = shown.pointsNorm[0];
  const box = shown.boxNorm;
  // The zoom loupe floats above the inspected spot (below it when the spot is
  // near the top of the picture), anchored to the point or region centre.
  const zoomAnchor =
    shown.kind === "zoom"
      ? box
        ? { x: (box[0] + box[2]) / 2, y: (box[1] + box[3]) / 2 }
        : (firstPoint ?? null)
      : null;
  const zoomAbove = zoomAnchor ? zoomAnchor.y >= 0.55 : false;
  // Measure label: centred on the line for a two-point measure, or floating
  // just above (below near the top edge) the point for a single-point one.
  const measurePoints = shown.kind === "measure" ? shown.pointsNorm : [];
  const measureMid =
    measurePoints.length >= 2
      ? {
          x: (measurePoints[0].x + measurePoints[1].x) / 2,
          y: (measurePoints[0].y + measurePoints[1].y) / 2,
        }
      : null;
  const measureLabelPoint = shown.badge ? (measureMid ?? measurePoints[0] ?? null) : null;
  const measureLabelBelow = !measureMid && measureLabelPoint ? measureLabelPoint.y < 0.18 : false;
  const measurePolyline = measurePoints.map((p) => `${p.x * 100} ${p.y * 100}`).join(" ");
  const measureLinePath =
    measurePoints.length >= 2
      ? measurePoints.map((p, i) => `${i === 0 ? "M" : "L"} ${p.x * 100} ${p.y * 100}`).join(" ")
      : "";

  return (
    <div className="pointer-events-none absolute inset-0 z-20 overflow-hidden" aria-hidden="true">
      <div className="absolute" style={{ left: `${r.x}%`, top: `${r.y}%`, width: `${r.width}%`, height: `${r.height}%` }}>
        {shown.kind === "shutter" && (
          <>
            <div className="horus-shutter-flash absolute inset-0 bg-white" />
            <CornerBrackets inset="3%" />
          </>
        )}

        {shown.kind === "zoom" && (
          <>
            {box ? (
              <div
                className="horus-zoom-box absolute rounded-[4px] border-2 border-white shadow-[0_0_0_1.5px_rgba(0,0,0,0.6)]"
                style={{
                  left: `${box[0] * 100}%`,
                  top: `${box[1] * 100}%`,
                  width: `${(box[2] - box[0]) * 100}%`,
                  height: `${(box[3] - box[1]) * 100}%`,
                }}
              />
            ) : firstPoint ? (
              <div
                className="horus-zoom-ring absolute z-10 rounded-full border-[3px] border-white shadow-[0_0_0_1.5px_rgba(0,0,0,0.6)]"
                style={{
                  left: `${firstPoint.x * 100}%`,
                  top: `${firstPoint.y * 100}%`,
                  width: "18%",
                  aspectRatio: "1",
                  maxWidth: 150,
                  minWidth: 54,
                }}
              />
            ) : null}
            {firstPoint && <PointMarker point={firstPoint} />}
            {zoomUrl && zoomAnchor && (
              <div
                className="absolute z-20"
                style={{
                  left: `${Math.min(0.75, Math.max(0.25, zoomAnchor.x)) * 100}%`,
                  top: `${zoomAnchor.y * 100}%`,
                  width: "min(46%, 320px)",
                  maxWidth: "calc(100% - 16px)",
                  minWidth: 132,
                  transform: zoomAbove
                    ? "translate(-50%, calc(-100% - 12px))"
                    : "translate(-50%, 12px)",
                }}
              >
                <div
                  className="horus-loupe-in overflow-hidden rounded-[10px] border-2 border-white/90 bg-black shadow-2xl"
                  style={{ transformOrigin: zoomAbove ? "50% 100%" : "50% 0%" }}
                >
                  <div className="flex items-center gap-1.5 bg-black/85 px-2 py-1 text-white">
                    <ZoomIn size={12} className="shrink-0" />
                    <span className="truncate text-[11px] font-semibold leading-none">{shown.label}</span>
                    {shown.detail && (
                      <span className="truncate font-mono text-[10px] leading-none text-white/65">{shown.detail}</span>
                    )}
                  </div>
                  <div className="relative">
                    <img src={zoomUrl} alt="" className="block w-full" />
                  </div>
                </div>
                <div
                  aria-hidden="true"
                  className={`absolute left-1/2 h-3 w-0.5 -translate-x-1/2 bg-white/85 shadow-[0_0_4px_rgba(0,0,0,0.6)] ${
                    zoomAbove ? "top-full" : "bottom-full"
                  }`}
                />
              </div>
            )}
          </>
        )}

        {shown.kind === "measure" && (
          <>
            {!shown.pointLabels?.length && measurePoints.length >= 2 && (
              <svg className="absolute inset-0 z-[9] h-full w-full" viewBox="0 0 100 100" preserveAspectRatio="none">
                {/* Soft dark underlay so the line reads on bright sky and dark ground alike. */}
                <polyline
                  points={measurePolyline}
                  fill="none"
                  stroke="rgba(0,0,0,0.35)"
                  strokeWidth="5"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  vectorEffect="non-scaling-stroke"
                />
                <polyline
                  points={measurePolyline}
                  fill="none"
                  stroke="white"
                  strokeWidth="2"
                  strokeDasharray="7 5"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  vectorEffect="non-scaling-stroke"
                  className="horus-measure-dash"
                  style={{ filter: "drop-shadow(0 0 1.5px rgba(0,0,0,0.6))" }}
                />
                <circle r="1.7" fill="white" stroke="rgba(0,0,0,0.65)" strokeWidth="0.7">
                  <animateMotion dur="1.4s" repeatCount="indefinite" path={measureLinePath} />
                </circle>
              </svg>
            )}
            {measurePoints.map((p, i) => (
              <MeasureEndpoint key={i} point={p} />
            ))}
            {shown.pointLabels?.map((label, i) => {
              const nearNeighbour = (shown.pointLabels ?? []).some(
                (other, j) =>
                  j !== i &&
                  Math.abs(other.point.x - label.point.x) < 0.14 &&
                  Math.abs(other.point.y - label.point.y) < 0.12,
              );
              const below = nearNeighbour || label.point.y < 0.18;
              return (
                <div
                  key={i}
                  className="absolute z-20"
                  style={{
                    left: `${Math.min(0.88, Math.max(0.12, label.point.x)) * 100}%`,
                    top: `${label.point.y * 100}%`,
                    transform: below ? "translate(-50%, 14px)" : "translate(-50%, calc(-100% - 14px))",
                  }}
                >
                  <div className="horus-effect-chip rounded-full border border-white/25 bg-black/85 px-2 py-0.5 shadow-[0_2px_10px_rgba(0,0,0,0.5)] backdrop-blur-[2px]">
                    <span className="whitespace-nowrap font-mono text-[11px] font-semibold leading-none text-white">
                      {label.text}
                    </span>
                  </div>
                </div>
              );
            })}
            {!shown.pointLabels?.length && measureLabelPoint && shown.badge && (
              <div
                className="absolute z-20"
                style={{
                  left: `${Math.min(0.88, Math.max(0.12, measureLabelPoint.x)) * 100}%`,
                  top: `${measureLabelPoint.y * 100}%`,
                  transform: measureMid
                    ? "translate(-50%, -50%)"
                    : measureLabelBelow
                      ? "translate(-50%, 14px)"
                      : "translate(-50%, calc(-100% - 14px))",
                }}
              >
                <div className="horus-effect-chip flex items-center gap-1.5 rounded-full border border-white/25 bg-black/85 px-2.5 py-1 shadow-[0_2px_10px_rgba(0,0,0,0.5)] backdrop-blur-[2px]">
                  <Ruler size={12} className="shrink-0 text-white/80" />
                  <span className="whitespace-nowrap font-mono text-[12px] font-semibold leading-none text-white">
                    {shown.badge}
                  </span>
                </div>
              </div>
            )}
            {shown.boxLabel && box && (
              <div
                className="absolute z-20"
                style={{
                  left: `${((box[0] + box[2]) / 2) * 100}%`,
                  top: `${box[1] * 100}%`,
                  transform: box[1] < 0.12 ? "translate(-50%, 8px)" : "translate(-50%, calc(-100% - 8px))",
                }}
              >
                <div className="horus-effect-chip rounded-full border border-white/25 bg-black/85 px-2 py-0.5 shadow-[0_2px_10px_rgba(0,0,0,0.5)] backdrop-blur-[2px]">
                  <span className="whitespace-nowrap font-mono text-[11px] font-semibold leading-none text-white">
                    {shown.boxLabel}
                  </span>
                </div>
              </div>
            )}
            {box && (
              <div
                className="absolute rounded-[4px] border-2 border-white shadow-[0_0_0_1.5px_rgba(0,0,0,0.6)]"
                style={{
                  left: `${box[0] * 100}%`,
                  top: `${box[1] * 100}%`,
                  width: `${(box[2] - box[0]) * 100}%`,
                  height: `${(box[3] - box[1]) * 100}%`,
                }}
              />
            )}
          </>
        )}

        {shown.kind === "scan" && (
          <div className="horus-scan-sweep absolute left-[3%] right-[3%] z-10">
            <div className="h-10 bg-gradient-to-t from-white/30 to-transparent" />
            <div className="h-[3px] rounded-full bg-white shadow-[0_0_12px_rgba(255,255,255,0.95)]" />
            <div className="h-10 bg-gradient-to-b from-white/30 to-transparent" />
          </div>
        )}



        {shown.kind !== "zoom" && (
        <div className="absolute bottom-3 left-1/2 z-30 max-w-[92%] -translate-x-1/2">
          <div className="horus-effect-chip flex items-center gap-1.5 rounded-full bg-black/75 py-1 pl-2 pr-2.5 text-white shadow-lg backdrop-blur-[2px]">
            <Icon size={13} className="shrink-0" />
            <span className="whitespace-nowrap text-[11.5px] font-semibold leading-none">{shown.label}</span>
            {shown.kind === "flight" && <MoveRight size={13} className="horus-nudge shrink-0" />}
            {shown.detail && (
              <span className="max-w-44 truncate font-mono text-[10.5px] leading-none text-white/75">{shown.detail}</span>
            )}
            {shown.phase === "done" && shown.tone && (
              <span
                className={`h-1.5 w-1.5 shrink-0 rounded-full ${shown.tone === "ok" ? "bg-emerald-400" : "bg-amber-400"}`}
              />
            )}
          </div>
        </div>
        )}
      </div>
    </div>
  );
}
