import { ArrowDown, ArrowLeft, ArrowRight, ArrowUp, Eye, LocateFixed } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { horusApi } from "../api";
import { bindSpectatorControls } from "../lib/spectatorControls";
import { type MjpegMeta, streamMjpeg } from "../mjpeg";
import type { CameraFrame, Molmo3OverlayData, SpectatorPreset, StudioStatus, TimelineEvent } from "../types";
import { Button } from "./common/Button";
import { Select } from "./common/Surface";

interface Props {
  token: string;
  mode: "camera" | "depth" | "3d" | "aiviews";
  studioStatus: StudioStatus | null;
  frame: CameraFrame | null;
  events: TimelineEvent[];
  controlsDisabled?: boolean;
  onManualMove: (action: string, params: Record<string, unknown>) => void;
  bench?: boolean;
  onSpectatorHeading?: (heading: number | null) => void;
  emptyLabel?: string;
  molmo3Overlay?: Molmo3OverlayData | null;
  onClearMolmo3Overlay?: () => void;
}

export function VisualStage({
  token,
  mode,
  studioStatus,
  frame,
  events,
  controlsDisabled = false,
  onManualMove,
  bench = false,
  onSpectatorHeading,
  emptyLabel,
  molmo3Overlay = null,
  onClearMolmo3Overlay,
}: Props) {
  const [preset, setPreset] = useState<SpectatorPreset>("follow");
  const [showTof, setShowTof] = useState(!bench);
  const [aiThumbUrls, setAiThumbUrls] = useState<Record<string, string>>({});
  const [selectedAiViewId, setSelectedAiViewId] = useState<string | null>(null);
  const [hasCanvasFrame, setHasCanvasFrame] = useState(false);
  const [canvasDims, setCanvasDims] = useState<{ w: number; h: number }>({ w: 640, h: 480 });
  const [streamFps, setStreamFps] = useState<number | null>(null);
  const [pitch, setPitch] = useState(-15);
  const [yaw, setYaw] = useState(0);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const spectatorControls = useRef<ReturnType<typeof bindSpectatorControls> | null>(null);
  const isRunning = studioStatus?.lifecycle === "running";
  const spectatorUrl = bench ? null : studioStatus?.spectator_url;
  const runId = bench ? null : studioStatus?.run_id;
  const has3d = Boolean(bench || spectatorUrl);
  const aiViews = events
    .filter((e) => e.kind === "ai_view" && typeof e.view_id === "string")
    .slice(-10)
    .reverse();
  const latestAiViewId = aiViews[0]?.view_id ? String(aiViews[0].view_id) : "";
  const activeAiViewId =
    selectedAiViewId && aiViews.some((ev) => String(ev.view_id) === selectedAiViewId)
      ? selectedAiViewId
      : latestAiViewId;

  useEffect(() => {
    setHasCanvasFrame(false);
    setStreamFps(null);
    if (!token) return;
    if (!bench && !isRunning) return;

    let streamUrl: string;
    if (mode === "3d" && has3d && canvasRef.current) {
      // getRandomValues also works on the phone's LAN HTTP origin.
      const viewId = Array.from(crypto.getRandomValues(new Uint8Array(16)), (n) =>
        n.toString(16).padStart(2, "0"),
      ).join("");
      const base = bench ? "/api/studio/bench" : "/api/studio";
      streamUrl = `${base}/spectator-stream?view=${viewId}&fps=25`;
      setPreset("follow");
      setShowTof(!bench);
      spectatorControls.current = bindSpectatorControls(canvasRef.current, token, bench, viewId, setPreset);
    } else if (mode === "camera") {
      streamUrl = "/api/frame/stream?fps=30";
    } else if (mode === "depth") {
      // The board only renders a depth JPEG while this stream is connected, so the tab
      // costs nothing when it is not selected. Depth inference itself runs at its own rate.
      streamUrl = "/api/depth/stream?fps=15";
    } else {
      return;
    }

    let frameCounter = 0;
    let windowStart = performance.now();

    const drawBitmap = (bitmap: ImageBitmap, meta: MjpegMeta | null) => {
      const canvas = canvasRef.current;
      if (!canvas) {
        bitmap.close();
        return;
      }
      if (canvas.width !== bitmap.width || canvas.height !== bitmap.height) {
        canvas.width = bitmap.width;
        canvas.height = bitmap.height;
        setCanvasDims({ w: bitmap.width, h: bitmap.height });
      }
      const ctx = canvas.getContext("2d", { alpha: false });
      if (ctx) {
        ctx.drawImage(bitmap, 0, 0);
        if (mode === "3d") {
          spectatorControls.current?.observe(meta?.spectator);
          onSpectatorHeading?.(meta?.spectator?.heading_deg ?? null);
        }
      }
      bitmap.close();
      setHasCanvasFrame(true);

      const now = performance.now();
      frameCounter += 1;
      const elapsed = now - windowStart;
      if (elapsed >= 1000) {
        setStreamFps(Math.round((frameCounter * 1000) / elapsed));
        frameCounter = 0;
        windowStart = now;
      }
    };

    const clearPose = () => {
      spectatorControls.current?.observe(undefined);
      if (mode === "3d") onSpectatorHeading?.(null);
    };
    const stopStream = streamMjpeg(streamUrl, token, {
      onFrame: drawBitmap,
      onError: clearPose,
      onEnd: clearPose,
    });
    return () => {
      stopStream();
      clearPose();
      spectatorControls.current?.close();
      spectatorControls.current = null;
    };
  }, [mode, isRunning, has3d, spectatorUrl, runId, token, bench, onSpectatorHeading]);

  useEffect(() => {
    setSelectedAiViewId(null);
  }, [latestAiViewId]);

  useEffect(() => {
    if (mode !== "aiviews" || !token) return;
    let active = true;
    for (const ev of aiViews) {
      const id = String(ev.view_id);
      if (aiThumbUrls[id]) continue;
      void horusApi
        .getAiViewBlobUrl(token, id)
        .then((url) => {
          if (active) setAiThumbUrls((prev) => ({ ...prev, [id]: url }));
          else URL.revokeObjectURL(url);
        })
        .catch(() => {});
    }
    return () => {
      active = false;
    };
  }, [mode, token, latestAiViewId, aiViews.length]);

  const nudgeGimbal = (dp: number, dy: number) => {
    const np = Math.max(-90, Math.min(45, pitch + dp));
    const ny = Math.max(-160, Math.min(160, yaw + dy));
    setPitch(np);
    setYaw(ny);
    onManualMove("look", { pitch_deg: np, yaw_deg: ny });
  };

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <div className="relative flex min-h-[320px] flex-1 items-center justify-center overflow-hidden bg-canvas p-2 lg:min-h-0">
        {(mode === "camera" || mode === "depth" || (mode === "3d" && has3d)) && (
          <canvas
            ref={canvasRef}
            aria-label={
              mode === "3d" ? "3D World Spectator Camera" : mode === "depth" ? "Depth Anything view" : "Drone camera"
            }
            style={mode === "3d" ? { touchAction: "none" } : undefined}
            className={`h-full w-full rounded-[6px] object-contain ${hasCanvasFrame ? "block" : "hidden"}`}
          />
        )}

        {mode === "camera" &&
          !hasCanvasFrame &&
          (frame?.image_base64 ? (
            <img
              src={`data:${frame.mime_type || "image/jpeg"};base64,${frame.image_base64}`}
              alt="Drone camera"
              className="h-full w-full rounded-[6px] object-contain"
            />
          ) : (
            <div className="flex flex-col items-center gap-2.5 text-muted">
              <Eye size={22} strokeWidth={1.6} />
              <span className="text-[14px]">Waiting for drone camera stream…</span>
            </div>
          ))}

        {mode === "depth" && !hasCanvasFrame && (
          <div className="flex flex-col items-center gap-2.5 text-muted">
            <Eye size={22} strokeWidth={1.6} />
            <span className="text-[14px]">Waiting for depth view…</span>
            <span className="text-[12.5px]">
              Depth Anything is available in Autonomous Vision Mode.
            </span>
          </div>
        )}

        {mode === "3d" && !hasCanvasFrame && (
          <span className="text-[14px] text-muted">
            {emptyLabel
              ?? (has3d ? "Connecting 3D spectator stream…" : "3D spectator view is only available in Built-in 3D mode.")}
          </span>
        )}

        {mode === "aiviews" &&
          (aiViews.length > 0 && activeAiViewId && aiThumbUrls[activeAiViewId] ? (
            <img
              src={aiThumbUrls[activeAiViewId]}
              alt="Camera frame viewed by AI"
              className="h-full w-full rounded-[6px] object-contain"
            />
          ) : (
            <span className="text-[14px] text-muted">No camera frame has been sent to the AI model yet.</span>
          ))}

        {(mode === "camera" || mode === "depth" || mode === "3d") && streamFps !== null && hasCanvasFrame && (
          <div className="pointer-events-none absolute bottom-3 left-3 font-mono text-[12px] font-bold text-green-400 tabular-nums drop-shadow-[0_1px_2px_rgba(0,0,0,0.9)]">
            {streamFps} fps
          </div>
        )}

        {mode === "camera" && molmo3Overlay && molmo3Overlay.elements.length > 0 && (() => {
          const vw = molmo3Overlay.width && molmo3Overlay.width > 0 ? molmo3Overlay.width : canvasDims.w;
          const vh = molmo3Overlay.height && molmo3Overlay.height > 0 ? molmo3Overlay.height : canvasDims.h;
          const rMain = Math.max(6, vw * 0.012);
          const rDot = Math.max(2.5, vw * 0.0045);
          const fontSize = Math.max(12, Math.round(vw * 0.022));
          const trackPalette = ["#38bdf8", "#f59e0b", "#a78bfa", "#fb7185", "#34d399"];
          return (
            <>
              {molmo3Overlay.elements.map((el, eIdx) =>
                (el.masks || []).map((m, mIdx) =>
                  m.overlay_data_url ? (
                    <img
                      key={`m3-mask-${eIdx}-${mIdx}`}
                      src={m.overlay_data_url}
                      alt="Molmo3 mask overlay"
                      className="pointer-events-none absolute inset-2 h-[calc(100%-1rem)] w-[calc(100%-1rem)] rounded-[6px] object-contain"
                    />
                  ) : null,
                ),
              )}
              <svg
                viewBox={`0 0 ${vw} ${vh}`}
                preserveAspectRatio="xMidYMid meet"
                className="pointer-events-none absolute inset-2 h-[calc(100%-1rem)] w-[calc(100%-1rem)]"
              >
                {molmo3Overlay.elements.map((el, eIdx) => {
                  const coords = el.coordinates || [];
                  const validPts = coords.filter(
                    (c) => typeof c.x_norm === "number" && typeof c.y_norm === "number",
                  );
                  if (validPts.length === 0) return null;

                  if (el.type === "video_tracks") {
                    const groups = new Map<string, typeof validPts>();
                    for (const pt of validPts) {
                      const key = pt.object_id !== undefined && pt.object_id !== null ? String(pt.object_id) : "0";
                      const arr = groups.get(key) || [];
                      arr.push(pt);
                      groups.set(key, arr);
                    }
                    return (
                      <g key={`m3-trk-${eIdx}`}>
                        {Array.from(groups.entries()).map(([tid, pts], gIdx) => {
                          const color = trackPalette[gIdx % trackPalette.length];
                          const last = pts[pts.length - 1];
                          const lx = last.x_norm! * vw;
                          const ly = last.y_norm! * vh;
                          return (
                            <g key={`m3-trkg-${tid}`}>
                              {pts.length > 1 && (
                                <polyline
                                  fill="none"
                                  stroke={color}
                                  strokeWidth={Math.max(2.5, vw * 0.0045)}
                                  strokeDasharray={`${Math.max(4, vw * 0.009)} ${Math.max(3, vw * 0.006)}`}
                                  strokeOpacity={0.9}
                                  points={pts
                                    .map((p) => `${(p.x_norm! * vw).toFixed(1)},${(p.y_norm! * vh).toFixed(1)}`)
                                    .join(" ")}
                                />
                              )}
                              {pts.slice(0, -1).map((p, pIdx) => (
                                <circle
                                  key={`m3-tpt-${pIdx}`}
                                  cx={p.x_norm! * vw}
                                  cy={p.y_norm! * vh}
                                  r={Math.max(3, vw * 0.005)}
                                  fill={color}
                                  stroke="#000"
                                  strokeWidth={1.5}
                                />
                              ))}
                              <circle cx={lx} cy={ly} r={rMain} fill="none" stroke="#000" strokeWidth={3} />
                              <circle cx={lx} cy={ly} r={rMain} fill="none" stroke={color} strokeWidth={2} />
                              <circle cx={lx} cy={ly} r={rDot} fill={color} />
                              <text
                                x={Math.min(vw - 80, lx + rMain + 4)}
                                y={Math.max(fontSize + 4, ly - rMain)}
                                fill={color}
                                stroke="#000"
                                strokeWidth={2.5}
                                paintOrder="stroke"
                                fontSize={fontSize}
                                fontWeight="600"
                              >
                                {`Track #${tid}${typeof last.time === "number" ? ` @${last.time.toFixed(1)}s` : ""}`}
                              </text>
                            </g>
                          );
                        })}
                      </g>
                    );
                  }

                  const is3dBox = el.type === "bounding_boxes_3d";
                  const color = el.type === "video_points" ? "#38bdf8" : is3dBox ? "#f59e0b" : "#34d399";
                  return (
                    <g key={`m3-g-${eIdx}`}>
                      {validPts.map((c, cIdx) => {
                        const cx = c.x_norm! * vw;
                        const cy = c.y_norm! * vh;
                        const tagParts: string[] = [];
                        if (typeof c.depth === "number" && c.depth > 0) tagParts.push(`${c.depth.toFixed(2)}m`);
                        if (typeof c.time === "number") tagParts.push(`${c.time.toFixed(1)}s`);
                        const labelText = tagParts.join(" ") || el.label || "";
                        const boxHalf = rMain * 1.4;
                        return (
                          <g key={`m3-pt-${eIdx}-${cIdx}`}>
                            {is3dBox ? (
                              <rect
                                x={cx - boxHalf}
                                y={cy - boxHalf}
                                width={boxHalf * 2}
                                height={boxHalf * 2}
                                fill="none"
                                stroke={color}
                                strokeWidth={2.5}
                              />
                            ) : (
                              <>
                                <circle cx={cx} cy={cy} r={rMain} fill="none" stroke="#000" strokeWidth={3} />
                                <circle cx={cx} cy={cy} r={rMain} fill="none" stroke={color} strokeWidth={2} />
                              </>
                            )}
                            <circle cx={cx} cy={cy} r={rDot} fill={color} />
                            {labelText && (
                              <text
                                x={Math.min(vw - 90, cx + rMain + 5)}
                                y={Math.max(fontSize + 4, cy - rMain)}
                                fill={color}
                                stroke="#000"
                                strokeWidth={2.5}
                                paintOrder="stroke"
                                fontSize={fontSize}
                                fontWeight="600"
                              >
                                {labelText}
                              </text>
                            )}
                          </g>
                        );
                      })}
                    </g>
                  );
                })}
              </svg>
              <div className="absolute top-4 right-4 flex items-center gap-2 rounded-[8px] border border-border bg-surface/90 px-2.5 py-1 text-[12px] text-primary">
                <span>Molmo3 ({molmo3Overlay.mode})</span>
                {onClearMolmo3Overlay && (
                  <button
                    type="button"
                    onClick={onClearMolmo3Overlay}
                    className="text-secondary hover:text-primary cursor-pointer"
                  >
                    Clear
                  </button>
                )}
              </div>
            </>
          );
        })()}

        {mode === "3d" && has3d && (
          <div className="absolute top-4 right-4 flex items-center gap-1.5 rounded-[8px] border border-border bg-surface p-1">
            <Select
              aria-label="3D camera preset"
              value={preset}
              onChange={(e) => spectatorControls.current?.selectPreset(e.target.value as SpectatorPreset)}
              className="!h-8 !w-auto !border-0 !bg-raised !px-2.5 !py-0 !text-[13px]"
            >
              <option value="follow">Follow</option>
              <option value="overhead">Overhead</option>
              <option value="orbit">Orbit</option>
              <option value="free">Free</option>
            </Select>
            <Button size="sm" variant="ghost" className="!h-8" onClick={() => spectatorControls.current?.selectPreset("follow")}>
              Reset View
            </Button>
            <Button size="sm" variant={showTof ? "primary" : "ghost"} className="!h-8" onClick={() => {
              spectatorControls.current?.setShowTof(!showTof);
              setShowTof(!showTof);
            }}>
              ToF Beams: {showTof ? "On" : "Off"}
            </Button>
          </div>
        )}
      </div>

      {mode === "aiviews" && aiViews.length > 1 && (
        <div className="flex shrink-0 flex-wrap gap-2 border-t border-border bg-surface px-4 py-2.5">
          {aiViews.slice(0, 6).map((ev) => {
            const id = String(ev.view_id);
            const selected = id === activeAiViewId;
            return aiThumbUrls[id] ? (
              <button
                key={id}
                type="button"
                onClick={() => setSelectedAiViewId(id)}
                className={`overflow-hidden rounded-[6px] border transition-colors cursor-pointer ${
                  selected ? "border-accent ring-1 ring-accent" : "border-border hover:border-border-strong"
                }`}
              >
                <img
                  src={aiThumbUrls[id]}
                  alt={String(ev.tool || "ai view")}
                  className="h-14 w-[76px] object-cover"
                />
              </button>
            ) : null;
          })}
        </div>
      )}

      <div className="flex shrink-0 flex-wrap items-center justify-between gap-2 border-t border-border bg-surface px-4 py-2.5">
        <span className="font-mono text-[12.5px] text-secondary tabular-nums">
          Gimbal: {pitch}° pitch · {yaw}° yaw
        </span>
        <div className="flex flex-wrap items-center gap-1.5">
          <Button
            size="sm"
            variant="secondary"
            disabled={controlsDisabled}
            onClick={() => nudgeGimbal(15, 0)}
            aria-label="Pitch gimbal up"
          >
            <ArrowUp size={14} /> Up
          </Button>
          <Button
            size="sm"
            variant="secondary"
            disabled={controlsDisabled}
            onClick={() => nudgeGimbal(-15, 0)}
            aria-label="Pitch gimbal down"
          >
            <ArrowDown size={14} /> Down
          </Button>
          <Button
            size="sm"
            variant="secondary"
            disabled={controlsDisabled}
            onClick={() => nudgeGimbal(0, -25)}
            aria-label="Pan gimbal left"
          >
            <ArrowLeft size={14} /> Left
          </Button>
          <Button
            size="sm"
            variant="secondary"
            disabled={controlsDisabled}
            onClick={() => nudgeGimbal(0, 25)}
            aria-label="Pan gimbal right"
          >
            Right <ArrowRight size={14} />
          </Button>
          <Button
            size="sm"
            variant="secondary"
            disabled={controlsDisabled}
            onClick={() => {
              setPitch(-90);
              setYaw(0);
              onManualMove("look", { pitch_deg: -90, yaw_deg: 0 });
            }}
          >
            Look Down
          </Button>
          <Button
            size="sm"
            variant="secondary"
            disabled={controlsDisabled}
            onClick={() => {
              setPitch(-15);
              setYaw(0);
              onManualMove("look", { pitch_deg: -15, yaw_deg: 0 });
            }}
          >
            <LocateFixed size={14} /> Center
          </Button>
        </div>
      </div>
    </div>
  );
}
