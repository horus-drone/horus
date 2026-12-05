import type { AutonomyStatus } from "../types";

interface Props {
  autonomy: AutonomyStatus;
}

/**
 * Read-only Autonomous Vision status strip under the camera. Emergency stopping lives
 * in the header HOLD button (it already cancels the autonomy skill: operator_emergency
 * stops the 20 Hz controller before holding), and the indoor/outdoor profile lives in
 * the flight deck's Settings tab, so neither is duplicated here.
 */
export function AutonomyFlightBar({ autonomy }: Props) {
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
    </div>
  );
}
