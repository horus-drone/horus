import { RotateCcw, Save } from "lucide-react";
import { useEffect, useState } from "react";
import { horusApi } from "../api";
import type { StudioSettingsData, StudioStatus } from "../types";
import { Button } from "./common/Button";
import { StatusDot } from "./common/StatusDot";
import { Switch } from "./common/Surface";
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
                hint="Drops only AI pilot traffic; telemetry & emergency buttons stay live."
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
                <span className="text-[11.5px] text-muted">Applies immediately to the running board.</span>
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
                hint={
                  draft.yoloEnabled
                    ? "Runs onboard YOLOv8n proposals on incoming camera frames (applies live)."
                    : "Disabled — skips YOLO inference (applies live)."
                }
                onChange={(v) => patch("yoloEnabled", v)}
              />
            </div>
            <div className="px-4 py-3">
              <Switch
                checked={draft.reidEnabled}
                label="Neural ReID Tracking"
                hint="Uses OSNet ONNX embeddings when installed, else color histogram (restart to apply)."
                onChange={(v) => patch("reidEnabled", v)}
              />
            </div>
            <div className="px-4 py-3">
              <Switch
                checked={draft.pointComp}
                label="Point Compensation"
                hint="Compensates target bearings for vehicle tilt during motion."
                onChange={(v) => patch("pointComp", v)}
              />
            </div>
            <RangeRow
              label="Default Gimbal Pitch"
              value={draft.gimbalPitch}
              valueLabel={`${Math.round(draft.gimbalPitch)}°`}
              min={-90}
              max={15}
              step={5}
              onChange={(v) => patch("gimbalPitch", v)}
            />
            <RangeRow
              label="Camera Stream Max FPS"
              value={draft.maxFps}
              valueLabel={`${Math.round(draft.maxFps)} fps`}
              min={1}
              max={30}
              step={1}
              hint="Live camera capture and MJPEG stream frame rate (decoupled from YOLO)."
              onChange={(v) => patch("maxFps", v)}
            />
            {draft.yoloEnabled && (
              <RangeRow
                label="YOLO Detector Max FPS"
                value={draft.detectorMaxFps}
                valueLabel={`${Math.round(draft.detectorMaxFps)} fps`}
                min={1}
                max={15}
                step={1}
                hint="Runs YOLO in the background at this rate without slowing the 30 fps stream."
                onChange={(v) => patch("detectorMaxFps", v)}
              />
            )}
            <RangeRow
              label="Open-Vocab Grounding Rate"
              value={draft.openVocabHz}
              valueLabel={`${draft.openVocabHz.toFixed(1)} Hz`}
              min={0.1}
              max={5.0}
              step={0.1}
              onChange={(v) => patch("openVocabHz", v)}
            />
            <RangeRow
              label="Frame Ring Buffer"
              value={draft.ringBufferS}
              valueLabel={`${draft.ringBufferS.toFixed(1)} s`}
              min={1.0}
              max={15.0}
              step={0.5}
              hint="How long recent frames stay addressable by frame_id for point()."
              onChange={(v) => patch("ringBufferS", v)}
            />
            <div className="flex items-center justify-between gap-3 px-4 py-3">
              <div className="flex flex-col gap-0.5">
                <span className="text-[13px] font-medium text-primary">AI Render Width</span>
                <span className="text-[11.5px] text-muted">Sharper frames use more tokens &amp; CPU.</span>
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
              value={draft.flightSpeed}
              valueLabel={`${draft.flightSpeed.toFixed(1)} m/s`}
              min={0.3}
              max={12.0}
              step={0.1}
              hint="Indoor scenes cap automatically at 2.0 m/s."
              onChange={(v) => patch("flightSpeed", v)}
            />
            <RangeRow
              label="Vertical Speed"
              value={draft.verticalSpeed}
              valueLabel={`${draft.verticalSpeed.toFixed(1)} m/s`}
              min={0.2}
              max={3.0}
              step={0.1}
              onChange={(v) => patch("verticalSpeed", v)}
            />
            <RangeRow
              label="Turn Rate"
              value={draft.turnRate}
              valueLabel={`${Math.round(draft.turnRate)} °/s`}
              min={10}
              max={120}
              step={5}
              onChange={(v) => patch("turnRate", v)}
            />
            <RangeRow
              label="Link-Loss Auto-RTH Delay"
              value={draft.rthDelay}
              valueLabel={`${Math.round(draft.rthDelay)} s`}
              min={3}
              max={300}
              step={3}
              hint="Hold duration before returning home when AI stops responding."
              onChange={(v) => patch("rthDelay", v)}
            />
          </div>
        </section>

        {/* Advanced Flight & Executor Limits */}
        <details className="horus-accordion rounded-[12px] border border-border bg-canvas">
          <summary className="px-4 py-3 text-[13px] font-medium text-primary">
            Advanced Executor &amp; Failsafe Limits
          </summary>
          <div className="divide-y divide-border border-t border-border">
            <RangeRow
              label="Waypoint Arrival Tolerance"
              value={draft.arrivalTolerance}
              valueLabel={`${draft.arrivalTolerance.toFixed(2)} m`}
              min={0.1}
              max={2.0}
              step={0.05}
              onChange={(v) => patch("arrivalTolerance", v)}
            />
            <RangeRow
              label="Command Lease TTL"
              value={draft.commandTtl}
              valueLabel={`${Math.round(draft.commandTtl)} s`}
              min={5}
              max={120}
              step={5}
              onChange={(v) => patch("commandTtl", v)}
            />
            <RangeRow
              label="Control Loop Rate"
              value={draft.controlHz}
              valueLabel={`${Math.round(draft.controlHz)} Hz`}
              min={10}
              max={20}
              step={1}
              hint="Velocity setpoint loop frequency sent to ArduPilot."
              onChange={(v) => patch("controlHz", v)}
            />
            <RangeRow
              label="Telemetry Freshness Limit"
              value={draft.telemetryMaxAge}
              valueLabel={`${draft.telemetryMaxAge.toFixed(1)} s`}
              min={0.5}
              max={10.0}
              step={0.5}
              hint="Maximum sample age before motion pauses for stale telemetry."
              onChange={(v) => patch("telemetryMaxAge", v)}
            />
            <RangeRow
              label="Precision Landing Stall Timeout"
              value={draft.landingStallS}
              valueLabel={`${Math.round(draft.landingStallS)} s`}
              min={3}
              max={60}
              step={1}
              hint="Hands back to ArduPilot LAND if AprilTag descent stalls."
              onChange={(v) => patch("landingStallS", v)}
            />
          </div>
        </details>

        {/* AI Pilot Limits */}
        <details className="horus-accordion rounded-[12px] border border-border bg-canvas">
          <summary className="px-4 py-3 text-[13px] font-medium text-primary">
            AI Pilot Turn &amp; Token Limits
          </summary>
          <div className="divide-y divide-border border-t border-border">
            <RangeRow
              label="Max Turns per Mission"
              value={draft.aiMaxTurns}
              valueLabel={`${Math.round(draft.aiMaxTurns)}`}
              min={5}
              max={100}
              step={5}
              onChange={(v) => patch("aiMaxTurns", v)}
            />
            <RangeRow
              label="Turn Timeout"
              value={draft.aiTimeoutS}
              valueLabel={`${Math.round(draft.aiTimeoutS)} s`}
              min={30}
              max={600}
              step={30}
              onChange={(v) => patch("aiTimeoutS", v)}
            />
            <RangeRow
              label="Max Output Tokens"
              value={draft.aiMaxTokens}
              valueLabel={`${Math.round(draft.aiMaxTokens)}`}
              min={1000}
              max={32000}
              step={1000}
              onChange={(v) => patch("aiMaxTokens", v)}
            />
          </div>
        </details>
      </div>
    </div>
  );
}
