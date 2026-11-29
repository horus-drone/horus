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
  studioStatus: StudioStatus | null;
  onUpdated: () => void;
}

interface FlightDraft {
  flightSpeed: number;
  verticalSpeed: number;
  turnRate: number;
  arrivalTolerance: number;
  commandTtl: number;
  rthDelay: number;
  gimbalPitch: number;
  maxFps: number;
  openVocabHz: number;
  renderWidthPx: number;
  pointComp: boolean;
}

function draftFromSettings(s?: Partial<StudioSettingsData>): FlightDraft {
  return {
    flightSpeed: s?.flight_speed_m_s ?? 1.2,
    verticalSpeed: s?.vertical_speed_m_s ?? 0.5,
    turnRate: s?.turn_rate_deg_s ?? 30,
    arrivalTolerance: s?.arrival_tolerance_m ?? 0.25,
    commandTtl: s?.command_ttl_s ?? 30,
    rthDelay: s?.link_loss_rth_delay_s ?? 30,
    gimbalPitch: s?.default_gimbal_pitch_deg ?? -15,
    maxFps: s?.camera_max_fps ?? 15,
    openVocabHz: s?.open_vocab_hz ?? 0.5,
    renderWidthPx: s?.perception_render_width_px ?? 640,
    pointComp: s?.perception_point_compensation ?? true,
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

export function FlightSettingsPanel({ token, studioStatus, onUpdated }: Props) {
  const toast = useToast();

  const [saved, setSaved] = useState<FlightDraft>(() => draftFromSettings());
  const [draft, setDraft] = useState<FlightDraft>(() => draftFromSettings());
  const [savingFlight, setSavingFlight] = useState(false);

  const [delayMs, setDelayMs] = useState(studioStatus?.link_shaper.delay_ms ?? 0);
  const [linkCut, setLinkCut] = useState(studioStatus?.link_shaper.link_cut ?? false);
  const [applyingShaper, setApplyingShaper] = useState(false);

  useEffect(() => {
    setDelayMs(studioStatus?.link_shaper.delay_ms ?? 0);
    setLinkCut(studioStatus?.link_shaper.link_cut ?? false);
  }, [studioStatus?.link_shaper.delay_ms, studioStatus?.link_shaper.link_cut]);

  useEffect(() => {
    let active = true;
    horusApi
      .getStudioSettings(token)
      .then((v) => {
        if (!active) return;
        const next = draftFromSettings(v.settings);
        setSaved(next);
        setDraft(next);
      })
      .catch(() => {});
    return () => {
      active = false;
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
        default_gimbal_pitch_deg: draft.gimbalPitch,
        camera_max_fps: draft.maxFps,
        open_vocab_hz: draft.openVocabHz,
        perception_render_width_px: draft.renderWidthPx,
        perception_point_compensation: draft.pointComp,
      });
      const next = draftFromSettings(updated.settings);
      setSaved(next);
      setDraft(next);
      onUpdated();
      toast.success("Session settings saved", "Restart the session to apply changes.");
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

  return (
    <div className="flex min-h-0 flex-1 flex-col">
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

        {/* Flight & Safety */}
        <section className="flex flex-col gap-2">
          <span className="px-0.5 text-[11.5px] font-semibold uppercase tracking-wider text-muted">
            Flight &amp; Safety · Restart to apply
          </span>
          <div className="divide-y divide-border rounded-[12px] border border-border bg-canvas">
            <RangeRow
              label="Cruise Speed"
              value={draft.flightSpeed}
              valueLabel={`${draft.flightSpeed.toFixed(1)} m/s`}
              min={0.3}
              max={5.0}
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
              min={5}
              max={120}
              step={5}
              hint="Hold duration before returning home when AI stops responding."
              onChange={(v) => patch("rthDelay", v)}
            />
          </div>
        </section>

        {/* Camera & Vision */}
        <section className="flex flex-col gap-2">
          <span className="px-0.5 text-[11.5px] font-semibold uppercase tracking-wider text-muted">
            Camera &amp; Vision · Restart to apply
          </span>
          <div className="divide-y divide-border rounded-[12px] border border-border bg-canvas">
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
              label="Perception Max FPS"
              value={draft.maxFps}
              valueLabel={`${Math.round(draft.maxFps)} fps`}
              min={1}
              max={15}
              step={1}
              onChange={(v) => patch("maxFps", v)}
            />
            <RangeRow
              label="Open-Vocab Grounding Rate"
              value={draft.openVocabHz}
              valueLabel={`${draft.openVocabHz.toFixed(1)} Hz`}
              min={0.1}
              max={2.0}
              step={0.1}
              onChange={(v) => patch("openVocabHz", v)}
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
            <div className="px-4 py-3">
              <Switch
                checked={draft.pointComp}
                label="Point Compensation"
                hint="Compensates target bearings for vehicle tilt during motion."
                onChange={(v) => patch("pointComp", v)}
              />
            </div>
          </div>
        </section>

        {/* Advanced limits */}
        <details className="horus-accordion rounded-[12px] border border-border bg-canvas">
          <summary className="px-4 py-3 text-[13px] font-medium text-primary">
            Advanced Motion Limits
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
          </div>
        </details>
      </div>
    </div>
  );
}
