import { Save, Unplug } from "lucide-react";
import { useEffect, useState } from "react";
import { horusApi } from "../api";
import type { StudioStatus } from "../types";
import { Button } from "./common/Button";
import { Field, Section, Select, SliderField, StatusBadge } from "./common/Surface";
import { useToast } from "./common/Toast";

interface Props {
  token: string;
  studioStatus: StudioStatus | null;
  onUpdated: () => void;
}

export function FlightSettingsPanel({ token, studioStatus, onUpdated }: Props) {
  const toast = useToast();

  const [flightSpeed, setFlightSpeed] = useState(1.2);
  const [verticalSpeed, setVerticalSpeed] = useState(0.5);
  const [turnRate, setTurnRate] = useState(30);
  const [arrivalTolerance, setArrivalTolerance] = useState(0.25);
  const [commandTtl, setCommandTtl] = useState(30);
  const [rthDelay, setRthDelay] = useState(30);
  const [gimbalPitch, setGimbalPitch] = useState(-15);
  const [maxFps, setMaxFps] = useState(5);
  const [openVocabHz, setOpenVocabHz] = useState(0.5);
  const [renderWidthPx, setRenderWidthPx] = useState(640);
  const [pointComp, setPointComp] = useState(true);
  const [savingFlight, setSavingFlight] = useState(false);

  const [delayMs, setDelayMs] = useState(studioStatus?.link_shaper.delay_ms ?? 0);
  const [linkCut, setLinkCut] = useState(studioStatus?.link_shaper.link_cut ?? false);
  const [applyingShaper, setApplyingShaper] = useState<string | null>(null);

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
        const s = v.settings;
        setFlightSpeed(s.flight_speed_m_s ?? 1.2);
        setVerticalSpeed(s.vertical_speed_m_s ?? 0.5);
        setTurnRate(s.turn_rate_deg_s ?? 30);
        setArrivalTolerance(s.arrival_tolerance_m ?? 0.25);
        setCommandTtl(s.command_ttl_s ?? 30);
        setRthDelay(s.link_loss_rth_delay_s ?? 30);
        setGimbalPitch(s.default_gimbal_pitch_deg ?? -15);
        setMaxFps(s.camera_max_fps ?? 15);
        setOpenVocabHz(s.open_vocab_hz ?? 0.5);
        setRenderWidthPx(s.perception_render_width_px ?? 640);
        setPointComp(s.perception_point_compensation ?? true);
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, [token]);

  const saveFlightSettings = async () => {
    setSavingFlight(true);
    try {
      await horusApi.putStudioSettings(token, {
        flight_speed_m_s: flightSpeed,
        vertical_speed_m_s: verticalSpeed,
        turn_rate_deg_s: turnRate,
        arrival_tolerance_m: arrivalTolerance,
        command_ttl_s: commandTtl,
        link_loss_rth_delay_s: rthDelay,
        default_gimbal_pitch_deg: gimbalPitch,
        camera_max_fps: maxFps,
        open_vocab_hz: openVocabHz,
        perception_render_width_px: renderWidthPx,
        perception_point_compensation: pointComp,
      });
      onUpdated();
      toast.success("Flight & Safety settings saved", "Restart an active session to apply changes.");
    } catch (e: unknown) {
      toast.error("Failed to save flight settings", e instanceof Error ? e.message : String(e));
    } finally {
      setSavingFlight(false);
    }
  };

  const applyShaper = async (key: string, nextDelay: number, nextCut: boolean) => {
    setApplyingShaper(key);
    setDelayMs(nextDelay);
    setLinkCut(nextCut);
    try {
      await horusApi.setLinkShaper(token, { delay_ms: nextDelay, jitter_ms: 0, link_cut: nextCut });
      onUpdated();
      if (nextCut) {
        toast.warning("AI link cut active", "Watch HOLDING -> auto_rth while telemetry stays live.");
      } else {
        toast.info(nextDelay === 0 ? "AI link latency restored (0 ms)" : `AI link latency set to ${nextDelay} ms`);
      }
    } catch (e: unknown) {
      toast.error("Link shaper failed", e instanceof Error ? e.message : String(e));
    } finally {
      setApplyingShaper(null);
    }
  };

  return (
    <div className="min-h-0 flex-1 overflow-y-auto p-4 flex flex-col gap-6">
      <Section
        title="AI Link-Loss & Latency Simulation"
        description="Fault testing (applies immediately): injects delay or drops ONLY the AI pilot MCP link. Live telemetry and emergency HOLD / LAND / HOME always stay responsive."
        action={
          <StatusBadge tone={linkCut ? "danger" : delayMs > 0 ? "warn" : "ok"} className="font-mono">
            {linkCut ? "AI Link Cut" : delayMs > 0 ? `${delayMs} ms Delay` : "Normal (0 ms)"}
          </StatusBadge>
        }
      >
        <div className="flex flex-col gap-3 rounded-[10px] border border-border bg-canvas p-4">
          <p className="text-[12.5px] text-secondary">
            Use this during an active session to verify that the drone holds position and triggers auto-RTH after the delay configured below.
          </p>
          <div className="flex flex-wrap items-center gap-2">
            {[0, 500, 1500, 3000].map((ms) => (
              <Button
                key={ms}
                size="sm"
                variant={delayMs === ms && !linkCut ? "primary" : "secondary"}
                loading={applyingShaper === `delay:${ms}`}
                onClick={() => void applyShaper(`delay:${ms}`, ms, false)}
              >
                {ms === 0 ? "0 ms (Normal)" : `${ms} ms Latency`}
              </Button>
            ))}
            <Button
              size="sm"
              variant={linkCut ? "danger" : "secondary"}
              loading={applyingShaper === "cut"}
              onClick={() => void applyShaper("cut", delayMs, !linkCut)}
            >
              {applyingShaper !== "cut" && <Unplug size={14} />} {linkCut ? "Restore AI Link" : "Cut AI Link"}
            </Button>
          </div>
        </div>
      </Section>

      <Section
        title="Flight, Camera & Perception"
        description="Motion speeds, failsafe timing, gimbal angle, and vision rates. Saved values apply when a session starts or restarts."
        action={
          <Button size="sm" variant="primary" loading={savingFlight} onClick={() => void saveFlightSettings()}>
            {!savingFlight && <Save size={13} />} {savingFlight ? "Saving…" : "Save Flight Settings"}
          </Button>
        }
      >
        <div className="flex flex-col gap-4">
          <div className="grid gap-4">
            <SliderField
              label="Cruise Speed"
              value={flightSpeed}
              valueLabel={`${flightSpeed.toFixed(1)} m/s`}
              min={0.3}
              max={5.0}
              step={0.1}
              hint="Horizontal travel speed. Indoor scenes cap automatically to 2.0 m/s for safety."
              onChange={setFlightSpeed}
            />
            <SliderField
              label="AI Link-Loss Auto-RTH Delay"
              value={rthDelay}
              valueLabel={`${Math.round(rthDelay)} s`}
              min={5}
              max={120}
              step={5}
              hint="How long the drone holds in place before returning home if the AI pilot stops responding."
              onChange={setRthDelay}
            />
            <SliderField
              label="Default Gimbal Pitch"
              value={gimbalPitch}
              valueLabel={`${Math.round(gimbalPitch)}°`}
              min={-90}
              max={15}
              step={5}
              hint="Starting camera tilt on takeoff. -90° looks straight down; -15° looks slightly ahead."
              onChange={setGimbalPitch}
            />
            <SliderField
              label="Perception Max FPS"
              value={maxFps}
              valueLabel={`${Math.round(maxFps)} fps`}
              min={1}
              max={15}
              step={1}
              hint="Upper frame rate for built-in YOLO detection and ReID person tracking."
              onChange={setMaxFps}
            />
            <SliderField
              label="Open-Vocab Grounding Rate"
              value={openVocabHz}
              valueLabel={`${openVocabHz.toFixed(1)} Hz`}
              min={0.1}
              max={2.0}
              step={0.1}
              hint="How often custom text labels are checked by the Visual Grounder service."
              onChange={setOpenVocabHz}
            />
          </div>

          <details className="rounded-[10px] border border-border bg-canvas px-4 py-3 text-[13px] text-secondary">
            <summary className="cursor-pointer select-none font-medium text-primary">
              Advanced Motion &amp; Perception Limits
            </summary>
            <div className="mt-4 grid gap-4">
              <SliderField
                label="Vertical Speed"
                value={verticalSpeed}
                valueLabel={`${verticalSpeed.toFixed(1)} m/s`}
                min={0.2}
                max={3.0}
                step={0.1}
                hint="Climb and descent speed for takeoff, altitude moves, and landing."
                onChange={setVerticalSpeed}
              />
              <SliderField
                label="Turn Rate"
                value={turnRate}
                valueLabel={`${Math.round(turnRate)} °/s`}
                min={10}
                max={120}
                step={5}
                hint="Default yaw rotation speed when turning in place."
                onChange={setTurnRate}
              />
              <SliderField
                label="Waypoint Arrival Tolerance"
                value={arrivalTolerance}
                valueLabel={`${arrivalTolerance.toFixed(2)} m`}
                min={0.1}
                max={2.0}
                step={0.05}
                hint="How close the drone must get before a go-to waypoint counts as reached."
                onChange={setArrivalTolerance}
              />
              <SliderField
                label="Command Lease TTL"
                value={commandTtl}
                valueLabel={`${Math.round(commandTtl)} s`}
                min={5}
                max={120}
                step={5}
                hint="Maximum duration a single motion command runs before timing out."
                onChange={setCommandTtl}
              />
              <Field label="Render Frame Width" hint="higher = sharper AI views, more CPU">
                <Select
                  value={String(renderWidthPx)}
                  onChange={(e) => setRenderWidthPx(Number(e.target.value))}
                >
                  <option value="320">320 px (Low bandwidth)</option>
                  <option value="480">480 px (Balanced)</option>
                  <option value="640">640 px (Default / Sharpest)</option>
                </Select>
              </Field>
              <div className="flex flex-col justify-center gap-1.5 rounded-[8px] border border-border bg-surface px-3.5 py-2.5">
                <label className="inline-flex cursor-pointer items-center gap-2.5 text-[13.5px] font-medium text-primary">
                  <input
                    type="checkbox"
                    checked={pointComp}
                    onChange={() => setPointComp((v) => !v)}
                  />
                  Point Compensation
                </label>
                <span className="text-[12px] text-muted">
                  Compensates target bearings for vehicle pitch/roll tilt during motion.
                </span>
              </div>
            </div>
          </details>
        </div>
      </Section>
    </div>
  );
}
