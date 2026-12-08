import { RotateCcw, Save } from "lucide-react";
import { useEffect, useState } from "react";
import { horusApi } from "../api";
import type { EnvironmentMode, Molmo3Status, StudioSettingsData, StudioStatus } from "../types";
import { Button } from "./common/Button";
import { StatusDot } from "./common/StatusDot";
import { Select, Switch } from "./common/Surface";
import { useToast } from "./common/Toast";

interface Props {
  token: string;
  active?: boolean;
  running: boolean;
  studioStatus: StudioStatus | null;
  onManualMove: (action: string, params: Record<string, unknown>) => Promise<boolean>;
  onUpdated: () => void;
}

interface FlightDraft {
  flightSpeed: number;
  verticalSpeed: number;
  turnRate: number;
  arrivalTolerance: number;
  commandTtl: number;
  rthDelay: number;
  controlHz: number;
  telemetryMaxAge: number;
  landingStallS: number;
  gimbalPitch: number;
  maxFps: number;
  cameraHfovDeg: number;
  detectorMaxFps: number;
  openVocabHz: number;
  renderWidthPx: number;
  ringBufferS: number;
  pointComp: boolean;
  yoloEnabled: boolean;
  reidEnabled: boolean;
  aiMaxTurns: number;
  aiTimeoutS: number;
  aiMaxTokens: number;
  molmo3VisionMode: "video" | "image";
  molmo3VideoFps: number;
  molmo3VideoDurationS: number;
  molmo3VideoMaxFrames: number;
  molmo3MaxCrops: number;
}

function draftFromSettings(s?: Partial<StudioSettingsData>): FlightDraft {
  return {
    flightSpeed: s?.flight_speed_m_s ?? 1.2,
    verticalSpeed: s?.vertical_speed_m_s ?? 0.5,
    turnRate: s?.turn_rate_deg_s ?? 30,
    arrivalTolerance: s?.arrival_tolerance_m ?? 0.25,
    commandTtl: s?.command_ttl_s ?? 30,
    rthDelay: s?.link_loss_rth_delay_s ?? 30,
    controlHz: s?.executor_control_hz ?? 15,
    telemetryMaxAge: s?.telemetry_max_age_s ?? 1.5,
    landingStallS: s?.precision_landing_stall_s ?? 12,
    gimbalPitch: s?.default_gimbal_pitch_deg ?? -15,
    maxFps: s?.camera_max_fps ?? 30,
    cameraHfovDeg: s?.camera_hfov_deg ?? 114.6,
    detectorMaxFps: s?.detector_max_fps ?? 5,
    openVocabHz: s?.open_vocab_hz ?? 0.5,
    renderWidthPx: s?.perception_render_width_px ?? 640,
    ringBufferS: s?.perception_ring_buffer_s ?? 5.0,
    pointComp: s?.perception_point_compensation ?? true,
    yoloEnabled: s?.perception_yolo_enabled ?? true,
    reidEnabled: s?.perception_reid_enabled ?? true,
    aiMaxTurns: s?.ai_max_turns ?? 40,
    aiTimeoutS: s?.ai_timeout_s ?? 180,
    aiMaxTokens: s?.ai_max_tokens ?? 8000,
    molmo3VisionMode: s?.molmo3_vision_mode === "image" ? "image" : "video",
    molmo3VideoFps: s?.molmo3_video_fps ?? 2.0,
    molmo3VideoDurationS: s?.molmo3_video_duration_s ?? 6.0,
    molmo3VideoMaxFrames: s?.molmo3_video_max_frames ?? 8,
    molmo3MaxCrops: s?.molmo3_max_crops ?? 0,
  };
}

function RangeRow({
  label,
  value,
  valueLabel,
  min,
  max,
  step,
  hint,
  onChange,
}: {
  label: string;
  value: number;
  valueLabel: string;
  min: number;
  max: number;
  step: number;
  hint?: string;
  onChange: (next: number) => void;
}) {
  return (
    <div className="flex flex-col gap-1.5 px-4 py-3">
      <div className="flex items-center justify-between gap-3">
        <span className="text-[13px] font-medium text-primary">{label}</span>
        <span className="rounded-[5px] bg-surface px-2 py-0.5 font-mono text-[12px] font-semibold text-primary tabular-nums">
          {valueLabel}
        </span>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        className="w-full"
      />
      {hint && <span className="text-[11.5px] text-muted">{hint}</span>}
    </div>
  );
}

export function FlightSettingsPanel({ token, active = true, running, studioStatus, onManualMove, onUpdated }: Props) {
  const toast = useToast();

  const [hydrated, setHydrated] = useState(false);
  const [saved, setSaved] = useState<FlightDraft>(() => draftFromSettings());
  const [draft, setDraft] = useState<FlightDraft>(() => draftFromSettings());
  const [savingFlight, setSavingFlight] = useState(false);

  const [delayMs, setDelayMs] = useState(studioStatus?.link_shaper.delay_ms ?? 0);
  const [linkCut, setLinkCut] = useState(studioStatus?.link_shaper.link_cut ?? false);
  const [applyingShaper, setApplyingShaper] = useState(false);

  const [perceptionMode, setPerceptionMode] = useState<"active" | "paused">("active");
  const [applyingMode, setApplyingMode] = useState(false);

  const [switchingEnv, setSwitchingEnv] = useState(false);
  const [molmo3Status, setMolmo3Status] = useState<Molmo3Status | null>(null);
  const [molmo3Busy, setMolmo3Busy] = useState<"load" | "unload" | null>(null);
  const envMode: EnvironmentMode = studioStatus?.autonomy?.environment_mode || "indoor";
  const envVisible = studioStatus?.autonomy?.control_system === "autonomy";

  useEffect(() => {
    if (!active) return;
    horusApi.getMolmo3Status(token).then(setMolmo3Status).catch(() => {});
  }, [active, token, running]);

  useEffect(() => {
    setDelayMs(studioStatus?.link_shaper.delay_ms ?? 0);
    setLinkCut(studioStatus?.link_shaper.link_cut ?? false);
  }, [studioStatus?.link_shaper.delay_ms, studioStatus?.link_shaper.link_cut]);

  useEffect(() => {
    let mounted = true;
    horusApi
      .getStudioSettings(token)
      .then((v) => {
        if (!mounted) return;
        const next = draftFromSettings(v.settings);
        setSaved(next);
        setDraft(next);
      })
      .catch(() => {})
      .finally(() => {
        if (mounted) {
          requestAnimationFrame(() => setHydrated(true));
        }
      });
    return () => {
      mounted = false;
    };
  }, [token]);

  const isDirty = (Object.keys(saved) as Array<keyof FlightDraft>).some((k) => saved[k] !== draft[k]);

  const patch = <K extends keyof FlightDraft>(key: K, value: FlightDraft[K]) => {
    setDraft((prev) => ({ ...prev, [key]: value }));
  };

  const saveFlightSettings = async () => {
    setSavingFlight(true);
    try {
      const updated = await horusApi.putStudioSettings(token, {
        flight_speed_m_s: draft.flightSpeed,
        vertical_speed_m_s: draft.verticalSpeed,
        turn_rate_deg_s: draft.turnRate,
        arrival_tolerance_m: draft.arrivalTolerance,
        command_ttl_s: draft.commandTtl,
        link_loss_rth_delay_s: draft.rthDelay,
        executor_control_hz: draft.controlHz,
        telemetry_max_age_s: draft.telemetryMaxAge,
        precision_landing_stall_s: draft.landingStallS,
        default_gimbal_pitch_deg: draft.gimbalPitch,
        camera_max_fps: draft.maxFps,
        camera_hfov_deg: draft.cameraHfovDeg,
        detector_max_fps: draft.detectorMaxFps,
        open_vocab_hz: draft.openVocabHz,
        perception_render_width_px: draft.renderWidthPx,
        perception_ring_buffer_s: draft.ringBufferS,
        perception_point_compensation: draft.pointComp,
        perception_yolo_enabled: draft.yoloEnabled,
        perception_reid_enabled: draft.reidEnabled,
        ai_max_turns: draft.aiMaxTurns,
        ai_timeout_s: draft.aiTimeoutS,
        ai_max_tokens: draft.aiMaxTokens,
        molmo3_vision_mode: draft.molmo3VisionMode,
        molmo3_video_fps: draft.molmo3VideoFps,
        molmo3_video_duration_s: draft.molmo3VideoDurationS,
        molmo3_video_max_frames: draft.molmo3VideoMaxFrames,
        molmo3_max_crops: draft.molmo3MaxCrops,
      });
      const next = draftFromSettings(updated.settings);
      setSaved(next);
      setDraft(next);
      onUpdated();
      toast.success(
        running ? "Settings applied live" : "Settings saved",
        running
          ? "Motion, camera, and YOLO changes are active now (ReID model changes apply on restart)."
          : "Values will apply when you start a session.",
      );
    } catch (e: unknown) {
      toast.error("Failed to save settings", e instanceof Error ? e.message : String(e));
    } finally {
      setSavingFlight(false);
    }
  };

  const applyShaper = async (nextDelay: number, nextCut: boolean) => {
    setApplyingShaper(true);
    setDelayMs(nextDelay);
    setLinkCut(nextCut);
    try {
      await horusApi.setLinkShaper(token, { delay_ms: nextDelay, jitter_ms: 0, link_cut: nextCut });
      onUpdated();
      if (nextCut) {
        toast.warning("AI link cut active", "Telemetry and HOLD / LAND / HOME stay live.");
      } else {
        toast.info(nextDelay === 0 ? "AI link latency restored (0 ms)" : `AI link latency set to ${nextDelay} ms`);
      }
    } catch (e: unknown) {
      toast.error("Link shaper failed", e instanceof Error ? e.message : String(e));
    } finally {
      setApplyingShaper(false);
    }
  };

  const applyEnvironmentMode = async (mode: EnvironmentMode) => {
    if (mode === envMode || switchingEnv) return;
    setSwitchingEnv(true);
    try {
      await horusApi.setAutonomyMode(token, { environment_mode: mode });
      onUpdated();
      toast.success(`Environment set to ${mode === "indoor" ? "Indoor" : "Outdoor"}`);
    } catch (e: unknown) {
      toast.error("Environment switch failed", e instanceof Error ? e.message : String(e));
    } finally {
      setSwitchingEnv(false);
    }
  };

  const applyPerceptionMode = async (mode: "active" | "paused") => {
    if (!running || applyingMode) return;
    setApplyingMode(true);
    setPerceptionMode(mode);
    try {
      const ok = await onManualMove("set_mode", { name: mode });
      if (ok) {
        toast.info(mode === "active" ? "Live detection active" : "Live detection paused");
      }
    } finally {
      setApplyingMode(false);
    }
  };

  return (
    <div
      className={`${active ? "flex min-h-0 flex-1 flex-col" : "hidden"} ${
        hydrated ? "" : "[&_.horus-switch]:!transition-none [&_.horus-switch::after]:!transition-none"
      }`}
    >
      {/* Compact sticky header */}
      <div className="flex shrink-0 items-center justify-between gap-2 border-b border-border bg-surface px-4 py-2.5">
        <div className="flex items-center gap-2">
          <span className="text-[13px] font-semibold text-primary">Session Tuning</span>
          {isDirty && (
            <span className="inline-flex items-center gap-1 rounded-full bg-warning/12 px-2 py-0.5 text-[11px] font-medium text-warning">
              Unsaved
            </span>
          )}
        </div>
        <div className="flex items-center gap-1.5">
          {isDirty && (
            <Button
              size="sm"
              variant="ghost"
              className="!h-8 !px-2.5 !text-[12.5px]"
              onClick={() => setDraft(saved)}
            >
              <RotateCcw size={12} /> Reset
            </Button>
          )}
          <Button
            size="sm"
            variant="primary"
            className="!h-8 !px-3 !text-[12.5px]"
            disabled={!isDirty}
            loading={savingFlight}
            onClick={() => void saveFlightSettings()}
          >
            {!savingFlight && <Save size={12} />} {savingFlight ? "Saving…" : "Save"}
          </Button>
        </div>
      </div>

      <div className="flex min-h-0 flex-1 flex-col gap-5 overflow-y-auto p-4">
        {/* Autonomous Vision environment profile (moved here from the camera bar) */}
        {envVisible && (
          <section className="flex flex-col gap-2">
            <span className="px-0.5 text-[11.5px] font-semibold uppercase tracking-wider text-muted">
              Environment Profile · Autonomous Vision
            </span>
            <span className="-mt-1 px-0.5 text-[11.5px] text-muted">
              Depth range, speed limit and obstacle brake for Autonomous Vision Mode.
            </span>
            <div className="grid grid-cols-2 gap-2">
              <button
                type="button"
                disabled={switchingEnv}
                onClick={() => void applyEnvironmentMode("indoor")}
                className={`rounded-[10px] border p-3 text-left transition-colors cursor-pointer disabled:opacity-50 ${
                  envMode === "indoor"
                    ? "border-accent bg-canvas ring-1 ring-accent"
                    : "border-border bg-canvas hover:border-border-strong"
                }`}
              >
                <div className="text-[13px] font-semibold text-primary">Indoor</div>
                <div className="mt-0.5 text-[11.5px] text-secondary">
                  Small rooms &amp; tight spaces, 0.6 m/s limit, 1.2 m obstacle brake
                </div>
              </button>
              <button
                type="button"
                disabled={switchingEnv}
                onClick={() => void applyEnvironmentMode("outdoor")}
                className={`rounded-[10px] border p-3 text-left transition-colors cursor-pointer disabled:opacity-50 ${
                  envMode === "outdoor"
                    ? "border-accent bg-canvas ring-1 ring-accent"
                    : "border-border bg-canvas hover:border-border-strong"
                }`}
              >
                <div className="text-[13px] font-semibold text-primary">Outdoor</div>
                <div className="mt-0.5 text-[11.5px] text-secondary">
                  Parks and fields, 1.5 m/s limit, 2.0 m obstacle brake
                </div>
              </button>
            </div>
          </section>
        )}

        {/* Live AI Link Fault Lab */}
        <section className="flex flex-col gap-2">
          <div className="flex items-center justify-between px-0.5">
            <span className="text-[11.5px] font-semibold uppercase tracking-wider text-muted">
              AI Link Fault Lab · Live
            </span>
            <StatusDot
              status={linkCut ? "danger" : delayMs > 0 ? "warn" : "ok"}
              label={linkCut ? "Link cut" : delayMs > 0 ? `${delayMs} ms` : "Normal"}
            />
          </div>
          <div className="divide-y divide-border rounded-[12px] border border-border bg-canvas">
            <div className="flex flex-col gap-2 px-4 py-3">
              <span className="text-[13px] font-medium text-primary">Inject AI Link Latency</span>
              <span className="-mt-1 text-[11.5px] text-muted">Adds a delay to AI commands to test how the drone behaves on a slow connection.</span>
              <div className="grid grid-cols-4 gap-1 rounded-[9px] border border-border bg-surface p-1">
                {[
                  { ms: 0, label: "0 ms" },
                  { ms: 500, label: "500 ms" },
                  { ms: 1500, label: "1.5 s" },
                  { ms: 3000, label: "3.0 s" },
                ].map((opt) => {
                  const active = delayMs === opt.ms && !linkCut;
                  return (
                    <button
                      key={opt.ms}
                      type="button"
                      disabled={applyingShaper}
                      onClick={() => void applyShaper(opt.ms, false)}
                      className={`h-7 rounded-[7px] font-mono text-[12px] font-medium transition-colors cursor-pointer disabled:opacity-50 ${
                        active
                          ? "bg-accent text-on-accent shadow-xs"
                          : "text-secondary hover:bg-hover hover:text-primary"
                      }`}
                    >
                      {opt.label}
                    </button>
                  );
                })}
              </div>
            </div>
            <div className="px-4 py-3">
              <Switch
                checked={linkCut}
                disabled={applyingShaper}
                label="Cut AI MCP Link"
                hint="Simulates a lost connection to the AI. The drone hovers, then returns home. HOLD / LAND / HOME buttons always keep working."
                onChange={(next) => void applyShaper(delayMs, next)}
              />
            </div>
          </div>
        </section>

        {/* Camera & Vision */}
        <section className="flex flex-col gap-2">
          <span className="px-0.5 text-[11.5px] font-semibold uppercase tracking-wider text-muted">
            Camera &amp; Vision
          </span>
          <div className="divide-y divide-border rounded-[12px] border border-border bg-canvas">
            <div className="flex items-center justify-between gap-3 px-4 py-3">
              <div className="flex flex-col gap-0.5">
                <span className="text-[13px] font-medium text-primary">Live Perception Mode</span>
                <span className="text-[11.5px] text-muted">Pause to stop object detection and save CPU. Resume any time.</span>
              </div>
              <div className="grid grid-cols-2 gap-1 rounded-[9px] border border-border bg-surface p-1">
                {(["active", "paused"] as const).map((mode) => (
                  <button
                    key={mode}
                    type="button"
                    disabled={!running || applyingMode}
                    onClick={() => void applyPerceptionMode(mode)}
                    className={`h-7 rounded-[7px] px-2.5 text-[12px] font-medium capitalize transition-colors cursor-pointer disabled:cursor-not-allowed disabled:opacity-45 ${
                      perceptionMode === mode
                        ? "bg-accent text-on-accent"
                        : "text-secondary hover:bg-hover hover:text-primary"
                    }`}
                  >
                    {mode}
                  </button>
                ))}
              </div>
            </div>
            <div className="px-4 py-3">
              <Switch
                checked={draft.yoloEnabled}
                label="YOLO Object Detection"
                hint="Finds people and objects in the camera view. Turn off to save CPU if you only need the video feed."
                onChange={(v) => patch("yoloEnabled", v)}
              />
            </div>
            <div className="px-4 py-3">
              <Switch
                checked={draft.reidEnabled}
                label="Neural ReID Tracking"
                hint="Helps keep the same ID on a person after they briefly leave view. Uses a neural model when installed. Applies on next session start."
                onChange={(v) => patch("reidEnabled", v)}
              />
            </div>
            <div className="px-4 py-3">
              <Switch
                checked={draft.pointComp}
                label="Point Compensation"
                hint="Corrects target directions for drone tilt and movement, so pointing at something stays accurate while flying."
                onChange={(v) => patch("pointComp", v)}
              />
            </div>
            <RangeRow
              label="Default Gimbal Pitch"
              hint="Camera tilt used after takeoff. 0° looks straight ahead, -90° looks straight down."
              value={draft.gimbalPitch}
              valueLabel={`${Math.round(draft.gimbalPitch)}°`}
              min={-90}
              max={15}
              step={5}
              onChange={(v) => patch("gimbalPitch", v)}
            />
            <RangeRow
              label="Camera HFOV"
              hint="Horizontal field of view of the live camera. Used to scale Depth Anything depth to metres and to place targets in the world. Built-in simulator scenes use their own camera value."
              value={draft.cameraHfovDeg}
              valueLabel={`${draft.cameraHfovDeg.toFixed(1)}°`}
              min={30}
              max={170}
              step={0.1}
              onChange={(v) => patch("cameraHfovDeg", v)}
            />
            <RangeRow
              label="Camera Stream Max FPS"
              hint="How smooth the live camera view is. Higher looks smoother but uses more CPU. Does not slow down YOLO."
              value={draft.maxFps}
              valueLabel={`${Math.round(draft.maxFps)} fps`}
              min={1}
              max={30}
              step={1}
              onChange={(v) => patch("maxFps", v)}
            />
            {draft.yoloEnabled && (
              <RangeRow
                label="YOLO Detector Max FPS"
                hint="How many times per second YOLO looks for objects. Lower saves CPU; higher reacts faster to new objects."
                value={draft.detectorMaxFps}
                valueLabel={`${Math.round(draft.detectorMaxFps)} fps`}
                min={1}
                max={15}
                step={1}
                onChange={(v) => patch("detectorMaxFps", v)}
              />
            )}
            <RangeRow
              label="Open-Vocab Grounding Rate"
              hint="How often the visual grounder searches for your custom text targets (e.g. red backpack)."
              value={draft.openVocabHz}
              valueLabel={`${draft.openVocabHz.toFixed(1)} Hz`}
              min={0.1}
              max={5.0}
              step={0.1}
              onChange={(v) => patch("openVocabHz", v)}
            />
            <RangeRow
              label="Frame Ring Buffer"
              hint="How many seconds of recent camera frames are remembered so the AI can point at something it saw a moment ago."
              value={draft.ringBufferS}
              valueLabel={`${draft.ringBufferS.toFixed(1)} s`}
              min={1.0}
              max={15.0}
              step={0.5}
              onChange={(v) => patch("ringBufferS", v)}
            />
            <div className="flex items-center justify-between gap-3 px-4 py-3">
              <div className="flex flex-col gap-0.5">
                <span className="text-[13px] font-medium text-primary">AI Render Width</span>
                <span className="text-[11.5px] text-muted">Size of images sent to the AI. Larger is sharper but costs more tokens.</span>
              </div>
              <div className="grid grid-cols-3 gap-1 rounded-[9px] border border-border bg-surface p-1">
                {[320, 480, 640].map((px) => (
                  <button
                    key={px}
                    type="button"
                    onClick={() => patch("renderWidthPx", px)}
                    className={`h-7 rounded-[7px] px-2.5 font-mono text-[12px] font-medium transition-colors cursor-pointer ${
                      draft.renderWidthPx === px
                        ? "bg-accent text-on-accent"
                        : "text-secondary hover:bg-hover hover:text-primary"
                    }`}
                  >
                    {px}px
                  </button>
                ))}
              </div>
            </div>
          </div>
        </section>

        {/* Flight & Safety */}
        <section className="flex flex-col gap-2">
          <span className="px-0.5 text-[11.5px] font-semibold uppercase tracking-wider text-muted">
            Flight &amp; Safety
          </span>
          <div className="divide-y divide-border rounded-[12px] border border-border bg-canvas">
            <RangeRow
              label="Cruise Speed"
              hint="Normal horizontal flying speed. Indoor rooms are capped at 2 m/s for safety."
              value={draft.flightSpeed}
              valueLabel={`${draft.flightSpeed.toFixed(1)} m/s`}
              min={0.3}
              max={12.0}
              step={0.1}
              onChange={(v) => patch("flightSpeed", v)}
            />
            <RangeRow
              label="Vertical Speed"
              hint="How fast the drone climbs and descends during takeoff, landing, and altitude changes."
              value={draft.verticalSpeed}
              valueLabel={`${draft.verticalSpeed.toFixed(1)} m/s`}
              min={0.2}
              max={3.0}
              step={0.1}
              onChange={(v) => patch("verticalSpeed", v)}
            />
            <RangeRow
              label="Turn Rate"
              hint="How fast the drone rotates in place when asked to turn."
              value={draft.turnRate}
              valueLabel={`${Math.round(draft.turnRate)} °/s`}
              min={10}
              max={120}
              step={5}
              onChange={(v) => patch("turnRate", v)}
            />
            <RangeRow
              label="Link-Loss Auto-RTH Delay"
              hint="If the AI stops responding, the drone hovers this long, then flies home automatically."
              value={draft.rthDelay}
              valueLabel={`${Math.round(draft.rthDelay)} s`}
              min={3}
              max={300}
              step={3}
              onChange={(v) => patch("rthDelay", v)}
            />
          </div>
        </section>

        {/* Advanced Flight & Executor Limits */}
        <section className="flex flex-col gap-2">
          <span className="px-0.5 text-[11.5px] font-semibold uppercase tracking-wider text-muted">
            Advanced Executor &amp; Failsafe Limits
          </span>
          <div className="divide-y divide-border rounded-[12px] border border-border bg-canvas">
            <RangeRow
              label="Waypoint Arrival Tolerance"
              hint="How close the drone must get to a target point before it counts as arrived. Smaller is more precise."
              value={draft.arrivalTolerance}
              valueLabel={`${draft.arrivalTolerance.toFixed(2)} m`}
              min={0.1}
              max={2.0}
              step={0.05}
              onChange={(v) => patch("arrivalTolerance", v)}
            />
            <RangeRow
              label="Command Lease TTL"
              hint="Minimum wall-clock lease for a queued or active move. Long legs raise it automatically to cover their flight time and a slow simulator; an obstructed leg still stops after a few seconds without progress."
              value={draft.commandTtl}
              valueLabel={`${Math.round(draft.commandTtl)} s`}
              min={5}
              max={120}
              step={5}
              onChange={(v) => patch("commandTtl", v)}
            />
            <RangeRow
              label="Control Loop Rate"
              hint="How often flight commands are sent to the autopilot. Higher is smoother but uses a bit more CPU."
              value={draft.controlHz}
              valueLabel={`${Math.round(draft.controlHz)} Hz`}
              min={10}
              max={20}
              step={1}
              onChange={(v) => patch("controlHz", v)}
            />
            <RangeRow
              label="Telemetry Freshness Limit"
              hint="If position or heading data is older than this, the drone pauses instead of flying on stale information."
              value={draft.telemetryMaxAge}
              valueLabel={`${draft.telemetryMaxAge.toFixed(1)} s`}
              min={0.5}
              max={10.0}
              step={0.5}
              onChange={(v) => patch("telemetryMaxAge", v)}
            />
            <RangeRow
              label="Precision Landing Stall Timeout"
              hint="If landing on the AprilTag pad stops making progress for this long, the autopilot's normal LAND takes over."
              value={draft.landingStallS}
              valueLabel={`${Math.round(draft.landingStallS)} s`}
              min={3}
              max={60}
              step={1}
              onChange={(v) => patch("landingStallS", v)}
            />
          </div>
        </section>

        {/* AI Pilot Limits */}
        <section className="flex flex-col gap-2">
          <span className="px-0.5 text-[11.5px] font-semibold uppercase tracking-wider text-muted">
            AI Pilot Turn &amp; Token Limits
          </span>
          <div className="divide-y divide-border rounded-[12px] border border-border bg-canvas">
            <RangeRow
              label="Max Turns per Mission"
              hint="Most tool-call rounds the built-in AI may use for one mission before it must stop."
              value={draft.aiMaxTurns}
              valueLabel={`${Math.round(draft.aiMaxTurns)}`}
              min={5}
              max={100}
              step={5}
              onChange={(v) => patch("aiMaxTurns", v)}
            />
            <RangeRow
              label="Turn Timeout"
              hint="Longest time the built-in AI may take to answer one step before it is cancelled."
              value={draft.aiTimeoutS}
              valueLabel={`${Math.round(draft.aiTimeoutS)} s`}
              min={30}
              max={600}
              step={30}
              onChange={(v) => patch("aiTimeoutS", v)}
            />
            <RangeRow
              label="Max Output Tokens"
              hint="Maximum length of one AI reply. Raise it if replies get cut off, especially with reasoning models."
              value={draft.aiMaxTokens}
              valueLabel={`${Math.round(draft.aiMaxTokens)}`}
              min={1000}
              max={32000}
              step={1000}
              onChange={(v) => patch("aiMaxTokens", v)}
            />
          </div>
        </section>

        {/* Molmo3 Vision & Live Video Controls */}
        <section className="flex flex-col gap-2">
          <div className="flex items-center justify-between px-0.5">
            <span className="text-[11.5px] font-semibold uppercase tracking-wider text-muted">
              Molmo3 Vision &amp; Live Video
            </span>
            <div className="flex items-center gap-1.5">
              {molmo3Status?.loaded ? (
                <Button
                  size="sm"
                  loading={molmo3Busy === "unload"}
                  disabled={!running}
                  onClick={() => {
                    setMolmo3Busy("unload");
                    void horusApi
                      .molmo3Lifecycle(token, "unload")
                      .then((st) => {
                        setMolmo3Status(st);
                        toast.info("Molmo3 unloaded");
                      })
                      .catch((e: unknown) =>
                        toast.error("Unload failed", e instanceof Error ? e.message : String(e)),
                      )
                      .finally(() => setMolmo3Busy(null));
                  }}
                >
                  Unload Molmo3
                </Button>
              ) : (
                <Button
                  size="sm"
                  loading={molmo3Busy === "load"}
                  disabled={!running || !molmo3Status?.readiness?.ready}
                  onClick={() => {
                    setMolmo3Busy("load");
                    void horusApi
                      .molmo3Lifecycle(token, "load")
                      .then((st) => {
                        setMolmo3Status(st);
                        toast.success("Molmo3 loaded");
                      })
                      .catch((e: unknown) =>
                        toast.error("Load failed", e instanceof Error ? e.message : String(e)),
                      )
                      .finally(() => setMolmo3Busy(null));
                  }}
                >
                  Load Molmo3
                </Button>
              )}
            </div>
          </div>
          <div className="divide-y divide-border rounded-[12px] border border-border bg-canvas">
            <div className="flex items-center justify-between gap-3 px-4 py-3">
              <div className="flex flex-col">
                <span className="text-[13px] font-medium text-primary">Mission Vision Mode</span>
                <span className="text-[11.5px] text-muted">
                  Feed Molmo3 the rolling live drone video clip or the latest single frame in Mission chat.
                </span>
              </div>
              <Select
                value={draft.molmo3VisionMode}
                onChange={(e) => patch("molmo3VisionMode", e.target.value === "image" ? "image" : "video")}
                className="!w-auto"
              >
                <option value="video">Live Video</option>
                <option value="image">Single Frame</option>
              </Select>
            </div>
            <RangeRow
              label="Video Sampling FPS"
              hint="How densely Molmo3 samples the live drone video buffer (default 2.0 fps, Molmo3 native cap)."
              value={draft.molmo3VideoFps}
              valueLabel={`${draft.molmo3VideoFps.toFixed(2)} fps`}
              min={0.25}
              max={2.0}
              step={0.25}
              onChange={(v) => patch("molmo3VideoFps", v)}
            />
            <RangeRow
              label="Video Clip Duration"
              hint="Trailing seconds of live flight footage sampled per Mission turn."
              value={draft.molmo3VideoDurationS}
              valueLabel={`${Math.round(draft.molmo3VideoDurationS)} s`}
              min={2}
              max={20}
              step={1}
              onChange={(v) => patch("molmo3VideoDurationS", v)}
            />
            <RangeRow
              label="Max Video Frames"
              hint="Upper bound on frames passed to Molmo3 per video turn."
              value={draft.molmo3VideoMaxFrames}
              valueLabel={`${Math.round(draft.molmo3VideoMaxFrames)}`}
              min={2}
              max={24}
              step={1}
              onChange={(v) => patch("molmo3VideoMaxFrames", v)}
            />
            <div className="flex items-center justify-between gap-3 px-4 py-3">
              <div className="flex flex-col">
                <span className="text-[13px] font-medium text-primary">Single-Frame Crops</span>
                <span className="text-[11.5px] text-muted">0 = auto-select by available VRAM (4 on 6 GB GPUs).</span>
              </div>
              <Select
                value={String(draft.molmo3MaxCrops)}
                onChange={(e) => patch("molmo3MaxCrops", Number(e.target.value))}
                className="!w-auto"
              >
                <option value="0">Auto</option>
                <option value="4">4 crops</option>
                <option value="8">8 crops</option>
                <option value="12">12 crops</option>
                <option value="24">24 crops</option>
              </Select>
            </div>
          </div>
        </section>
      </div>
    </div>
  );
}
