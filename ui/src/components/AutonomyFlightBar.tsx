import { OctagonX } from "lucide-react";
import { useState } from "react";
import { horusApi } from "../api";
import type { EnvironmentMode, AutonomyStatus } from "../types";
import { Button } from "./common/Button";
import { useToast } from "./common/Toast";

interface Props {
  token: string;
  autonomy: AutonomyStatus;
  onUpdated: () => void;
}

export function AutonomyFlightBar({ token, autonomy, onUpdated }: Props) {
  const toast = useToast();
  const [stopping, setStopping] = useState(false);
  const [switchingEnv, setSwitchingEnv] = useState(false);

  const envMode: EnvironmentMode = autonomy.environment_mode || "indoor";
  const gStats = autonomy.grounding || autonomy.gemini;
  const rawSpotter = autonomy.grounding_provider || autonomy.grounding?.provider || "agent";
  const spotter =
    rawSpotter === "agent"
      ? "Agent Vision"
      : rawSpotter === "gemini"
        ? "Gemini ER 2"
        : rawSpotter === "local"
          ? `Local | ${(
              autonomy.local_vlm?.mode === "managed"
                ? autonomy.local_vlm?.model_dir
                : autonomy.local_vlm?.model || gStats?.model || "local"
            )}`
          : "Moondream";
  const lock = autonomy.locked_target;
  const isOov = autonomy.tracker_state === "out_of_view" || autonomy.tracking_health === "out_of_view";
  const oovDir = lock?.offscreen_direction ? lock.offscreen_direction.toUpperCase() : null;
  const trackerScore = autonomy.tracker_score ?? lock?.tracking_score;
  const scorePct = isOov
    ? oovDir
      ? ` [Out of View: ${oovDir}]`
      : " [Out of View]"
    : trackerScore != null
      ? ` ${Math.round(trackerScore * 100)}%`
      : "";
  const lockLabel = lock
    ? lock.track_id != null
      ? `#${lock.track_id} ${(lock.description || lock.class_name || "").slice(0, 18)}${scorePct}${lock.distance_m != null ? ` (${lock.distance_m.toFixed(1)}m)` : ""}`.trim()
      : lock.point
        ? `Point [${lock.point.join(", ")}]`
        : "Locked"
    : "None";
  const gimbalTxt = autonomy.gimbal
    ? `P:${autonomy.gimbal.pitch_deg.toFixed(0)} Y:${autonomy.gimbal.yaw_deg.toFixed(0)}`
    : "--";

  const handleToggleEnv = async (nextEnv: EnvironmentMode) => {
    if (nextEnv === envMode || switchingEnv) return;
    setSwitchingEnv(true);
    try {
      await horusApi.setAutonomyMode(token, { environment_mode: nextEnv });
      onUpdated();
    } catch (e: unknown) {
      toast.error("Environment switch failed", e instanceof Error ? e.message : String(e));
    } finally {
      setSwitchingEnv(false);
    }
  };

  const handleEmergencyHover = async () => {
    setStopping(true);
    try {
      await Promise.allSettled([
        horusApi.stopAutonomyHover(token),
        horusApi.sendEmergency(token, "hold"),
      ]);
      onUpdated();
      toast.warning("Emergency Stop / Hover commanded");
    } finally {
      setStopping(false);
    }
  };

  return (
    <div className="flex shrink-0 flex-wrap items-center justify-between gap-2.5 border-b border-border bg-raised px-4 py-2 text-[12px]">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-1 font-mono text-secondary tabular-nums">
        <span>
          <span className="text-muted">SPOTTER </span>
          <strong className="text-primary">{spotter}</strong>
        </span>
        <span>
          <span className="text-muted">VIS </span>
          <strong className="text-primary">{(autonomy.vision_fps ?? 0).toFixed(1)}fps</strong>
        </span>
        <span>
          <span className="text-muted">TRK </span>
          <strong className="text-primary">{(autonomy.tracker_fps ?? 0).toFixed(1)}fps</strong>
        </span>
        <span>
          <span className="text-muted">DEP </span>
          <strong className="text-primary">{(autonomy.depth_fps ?? 0).toFixed(1)}fps</strong>
        </span>
        <span>
          <span className="text-muted">VRAM </span>
          <strong className="text-primary">{(autonomy.vram_mb ?? 0).toFixed(0)}MB</strong>
        </span>
        <span>
          <span className="text-muted">GIM </span>
          <strong className="text-primary">{gimbalTxt}</strong>
        </span>
        <span>
          <span className="text-muted">SKILL </span>
          <strong className="text-primary">{autonomy.active_skill || autonomy.hud_phase || "idle"}</strong>
        </span>
        <span>
          <span className="text-muted">LOCK </span>
          <strong className="text-primary">{lockLabel}</strong>
        </span>
        <span>
          <span className="text-muted">CALLS </span>
          <strong className="text-primary">
            {gStats?.calls_mission ?? 0}/{gStats?.max_calls_per_mission ?? 25} ({gStats?.last_latency_ms ?? 0}ms)
          </strong>
        </span>
      </div>

      <div className="flex items-center gap-2">
        <div className="inline-flex rounded-[6px] border border-border bg-surface p-0.5" role="group" aria-label="Autonomous Vision environment">
          <button
            type="button"
            disabled={switchingEnv}
            onClick={() => void handleToggleEnv("indoor")}
            className={`rounded-[5px] px-2.5 py-1 text-[11.5px] font-medium transition-colors cursor-pointer ${
              envMode === "indoor" ? "bg-accent text-on-accent shadow-xs" : "text-secondary hover:text-primary"
            }`}
          >
            Indoor
          </button>
          <button
            type="button"
            disabled={switchingEnv}
            onClick={() => void handleToggleEnv("outdoor")}
            className={`rounded-[5px] px-2.5 py-1 text-[11.5px] font-medium transition-colors cursor-pointer ${
              envMode === "outdoor" ? "bg-accent text-on-accent shadow-xs" : "text-secondary hover:text-primary"
            }`}
          >
            Outdoor
          </button>
        </div>
        <Button
          size="sm"
          variant="danger"
          loading={stopping}
          onClick={() => void handleEmergencyHover()}
        >
          <OctagonX size={14} /> Emergency Stop / Hover
        </Button>
      </div>
    </div>
  );
}
