import { Eye } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { bindSpectatorControls } from "../lib/spectatorControls";
import { latestCameraEffect } from "../lib/toolViz";
import { type MjpegMeta, streamMjpeg } from "../mjpeg";
import type { CameraFrame, SpectatorPreset, StudioStatus, TimelineEvent } from "../types";
import { Button } from "./common/Button";
import { Select } from "./common/Surface";
import { CameraToolEffect, type ImageRectPct } from "./CameraToolEffect";

interface Props {
  token: string;
  mode: "camera" | "depth" | "3d";
  studioStatus: StudioStatus | null;
  frame: CameraFrame | null;
  events: TimelineEvent[];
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
  bench = false,
  onSpectatorHeading,
  emptyLabel,
}: Props) {
  const [preset, setPreset] = useState<SpectatorPreset>("follow");
  const [showTof, setShowTof] = useState(!bench);
  const [hasCanvasFrame, setHasCanvasFrame] = useState(false);
  const [streamFps, setStreamFps] = useState<number | null>(null);
  const [stageSize, setStageSize] = useState<{ w: number; h: number } | null>(null);
  const [bitmapSize, setBitmapSize] = useState<{ w: number; h: number } | null>(null);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const stageRef = useRef<HTMLDivElement | null>(null);
  const bitmapSizeRef = useRef<{ w: number; h: number } | null>(null);
  const spectatorControls = useRef<ReturnType<typeof bindSpectatorControls> | null>(null);
  const isRunning = studioStatus?.lifecycle === "running";
  const spectatorUrl = bench ? null : studioStatus?.spectator_url;
  const runId = bench ? null : studioStatus?.run_id;
  const has3d = Boolean(bench || spectatorUrl);
  const cameraEffect = useMemo(() => latestCameraEffect(events), [events]);

  // The canvas letterboxes its bitmap (object-contain), so tool overlays need
  // the drawn picture's rect inside the stage, not the whole stage box.
  useEffect(() => {
    const el = stageRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => {
      setStageSize({ w: el.clientWidth, h: el.clientHeight });
    });
    ro.observe(el);
    setStageSize({ w: el.clientWidth, h: el.clientHeight });
    return () => ro.disconnect();
  }, []);

  const imageRect: ImageRectPct | undefined = useMemo(() => {
    if (!stageSize || !bitmapSize || stageSize.w === 0 || stageSize.h === 0) return undefined;
    const pad = 16; // the stage has p-2 around the canvas
    const availW = Math.max(0, stageSize.w - pad);
    const availH = Math.max(0, stageSize.h - pad);
    const scale = Math.min(availW / bitmapSize.w, availH / bitmapSize.h);
    const drawnW = bitmapSize.w * scale;
    const drawnH = bitmapSize.h * scale;
    return {
      x: ((stageSize.w - drawnW) / 2 / stageSize.w) * 100,
      y: ((stageSize.h - drawnH) / 2 / stageSize.h) * 100,
      width: (drawnW / stageSize.w) * 100,
      height: (drawnH / stageSize.h) * 100,
    };
  }, [stageSize, bitmapSize]);

  useEffect(() => {
    setHasCanvasFrame(false);
    setStreamFps(null);
    bitmapSizeRef.current = null;
    setBitmapSize(null);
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
        const prev = bitmapSizeRef.current;
        if (!prev || prev.w !== bitmap.width || prev.h !== bitmap.height) {
          bitmapSizeRef.current = { w: bitmap.width, h: bitmap.height };
          setBitmapSize(bitmapSizeRef.current);
        }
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

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <div
        ref={stageRef}
        className="relative flex min-h-[320px] flex-1 items-center justify-center overflow-hidden bg-canvas p-2 lg:min-h-0"
      >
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

        {mode === "camera" && (
          <CameraToolEffect effect={cameraEffect} rect={imageRect} token={token} />
        )}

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
    </div>
  );
}
