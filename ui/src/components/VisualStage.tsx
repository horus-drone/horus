import { ArrowDown, ArrowLeft, ArrowRight, ArrowUp, Eye, LocateFixed } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { horusApi } from "../api";
import { bindSpectatorControls } from "../lib/spectatorControls";
import { type MjpegMeta, streamMjpeg } from "../mjpeg";
import type { CameraFrame, SpectatorPreset, StudioStatus, TimelineEvent } from "../types";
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
}: Props) {
  const [preset, setPreset] = useState<SpectatorPreset>("follow");
  const [showTof, setShowTof] = useState(!bench);
  const [aiThumbUrls, setAiThumbUrls] = useState<Record<string, string>>({});
  const [selectedAiViewId, setSelectedAiViewId] = useState<string | null>(null);
  const [hasCanvasFrame, setHasCanvasFrame] = useState(false);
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
              mode === "3d" ? "3D World Spectator Camera" : mode === "depth" ? "Depth Anything 3 view" : "Drone camera"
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
