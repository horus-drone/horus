import clsx from "clsx";
import { useEffect, useRef, useState } from "react";
import { createPulseLoop } from "../../lib/rcPulseLoop";
import type { EmergencyAction, LoopState, PulseLoop } from "../../lib/rcPulseLoop";
import {
  CENTER,
  PULSE_MS,
  describeCommand,
  isCentered,
  keysToSticks,
  mergeStick,
  sticksToCommand,
} from "../../lib/rcSticks";
import type { Frame, RcCommand, SpeedSetting, StickPos } from "../../lib/rcSticks";
import { Button } from "../common/Button";
import { VirtualStick } from "./VirtualStick";

export interface EmergencySignal {
  seq: number;
  action: EmergencyAction;
}

export interface RcControllerProps {
  running: boolean;
  /** Tab visible; false stops the loop and ignores keys. */
  active: boolean;
  /** Desktop true, phone false. */
  keyboard: boolean;
  /**
   * Read at each pulse. null = body frame. undefined = a camera frame is wanted but not known at
   * this moment: the right stick then contributes nothing (never a silent body-frame fallback).
   */
  getFrame: () => Frame | undefined;
  /** Set: the right stick is greyed out with this reason and contributes nothing. */
  rightBlockedReason?: string;
  /** Shown on both sticks while no session runs. */
  idleReason?: string;
  emergency: EmergencySignal;
  onCommand: (cmd: RcCommand) => Promise<boolean>;
  onTakeOff: () => void;
  onEmergency: (action: EmergencyAction) => void;
  /** Hide the Land button. Used in the Flight Deck Manual tab, where the header LAND button is the same operator emergency. */
  hideLandButton?: boolean;
  showCameraAligned?: { checked: boolean; disabled: boolean; onChange: (v: boolean) => void };
}

const SPEED_OPTIONS: { value: SpeedSetting; label: string }[] = [
  { value: "slow", label: "Slow" },
  { value: "medium", label: "Medium" },
  { value: "full", label: "Full" },
];

const KEY_CODES = new Set([
  "KeyW", "KeyS", "KeyA", "KeyD", "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight",
]);

/** Input types that do not take typed text: keys still fly while one of these has focus. */
const NON_TEXT_INPUT_TYPES = new Set([
  "checkbox", "radio", "button", "submit", "reset", "range", "color", "file", "image",
]);

function isTextTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  if (target.isContentEditable) return true;
  if (target instanceof HTMLTextAreaElement || target instanceof HTMLSelectElement) return true;
  if (target instanceof HTMLInputElement) return !NON_TEXT_INPUT_TYPES.has(target.type.toLowerCase());
  return false;
}

export function RcController({
  running,
  active,
  keyboard,
  getFrame,
  rightBlockedReason,
  idleReason = "No active session",
  emergency,
  onCommand,
  onTakeOff,
  onEmergency,
  hideLandButton = false,
  showCameraAligned,
}: RcControllerProps) {
  const [speed, setSpeed] = useState<SpeedSetting>("medium");
  const [loopState, setLoopState] = useState<LoopState>("idle");
  // Merged positions, for drawing only; the loop reads the refs below.
  const [drawn, setDrawn] = useState<{ left: StickPos; right: StickPos }>({ left: CENTER, right: CENTER });
  // Bumped on every reset: remounts the sticks so a pointer still captured lets go.
  const [stickEpoch, setStickEpoch] = useState(0);

  const pointerLeft = useRef<StickPos>(CENTER);
  const pointerRight = useRef<StickPos>(CENTER);
  const keysDown = useRef<Set<string>>(new Set());

  // Latest props for the loop's callbacks (the loop lives for the whole mount).
  const latest = useRef({ speed, getFrame, rightBlockedReason, onCommand, onEmergency, onTakeOff });
  latest.current = { speed, getFrame, rightBlockedReason, onCommand, onEmergency, onTakeOff };

  const sticks = () => {
    const k = keysToSticks(keysDown.current);
    return {
      left: mergeStick(pointerLeft.current, k.left),
      right: mergeStick(pointerRight.current, k.right),
    };
  };

  const currentCommand = (): RcCommand | null => {
    const { left, right } = sticks();
    const l = latest.current;
    const frame = l.getFrame();
    const rightEnabled = !l.rightBlockedReason && frame !== undefined;
    return sticksToCommand(left, right, l.speed, frame ?? null, rightEnabled);
  };

  const loopRef = useRef<PulseLoop | null>(null);
  if (loopRef.current === null) {
    loopRef.current = createPulseLoop<RcCommand>({
      getCommand: currentCommand,
      send: (cmd) => latest.current.onCommand(cmd),
      reassertEmergency: (a) => latest.current.onEmergency(a),
      intervalMs: PULSE_MS,
      now: () => performance.now(),
      setTimer: (fn, ms) => window.setTimeout(fn, ms),
      clearTimer: (h) => window.clearTimeout(h as number),
      onState: setLoopState,
    });
  }
  const loop = loopRef.current;

  /** Recompute the drawn sticks and tell the loop whether both are centred. */
  const changed = () => {
    const s = sticks();
    setDrawn(s);
    loop.update(isCentered(s.left) && isCentered(s.right));
  };

  /** Recentre everything (keys, pointers) and halt the loop. */
  const resetAndStop = () => {
    keysDown.current.clear();
    pointerLeft.current = CENTER;
    pointerRight.current = CENTER;
    loop.stop();
    setDrawn({ left: CENTER, right: CENTER });
    setStickEpoch((e) => e + 1);
  };

  /** Stop the pulses at once, then let the App send the emergency. */
  const emergencyNow = (action: EmergencyAction) => {
    loop.emergency(action);
    latest.current.onEmergency(action);
  };

  // Unmount: recentre and stop.
  useEffect(() => {
    return () => {
      keysDown.current.clear();
      pointerLeft.current = CENTER;
      pointerRight.current = CENTER;
      loop.stop();
    };
  }, [loop]);

  // Session stopped or tab hidden: recentre and stop.
  useEffect(() => {
    if (!running || !active) resetAndStop();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [running, active]);

  // Window blur / document hidden: recentre and stop.
  useEffect(() => {
    const onBlur = () => resetAndStop();
    const onVisibility = () => {
      if (document.visibilityState === "hidden") resetAndStop();
    };
    window.addEventListener("blur", onBlur);
    document.addEventListener("visibilitychange", onVisibility);
    return () => {
      window.removeEventListener("blur", onBlur);
      document.removeEventListener("visibilitychange", onVisibility);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Any emergency (top bar, phone bar, keys, buttons): stop and disarm. Skips the value seen at mount.
  const seenSeq = useRef(emergency.seq);
  useEffect(() => {
    if (emergency.seq === seenSeq.current) return;
    seenSeq.current = emergency.seq;
    loop.emergency(emergency.action);
  }, [emergency.seq, emergency.action, loop]);

  // Keyboard (desktop, tab shown, session running).
  useEffect(() => {
    if (!keyboard || !active || !running) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (isTextTarget(e.target)) return;
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      if (e.code === "Space") {
        e.preventDefault();
        if (!e.repeat) emergencyNow("hold");
        return;
      }
      if (e.code === "KeyT") {
        if (!e.repeat) latest.current.onTakeOff();
        return;
      }
      if (!KEY_CODES.has(e.code)) return;
      if (e.code.startsWith("Arrow")) e.preventDefault();
      if (keysDown.current.has(e.code)) return;
      // Only a fresh press counts: a key still held through a blur or reset (auto-repeat) does not fly.
      if (e.repeat) return;
      keysDown.current.add(e.code);
      changed();
    };
    const onKeyUp = (e: KeyboardEvent) => {
      // A focused button or checkbox activates on Space at keyup: block it so nothing follows the Hold.
      if (e.code === "Space" && !isTextTarget(e.target)) {
        e.preventDefault();
        return;
      }
      if (!keysDown.current.has(e.code)) return;
      if (e.code.startsWith("Arrow")) e.preventDefault();
      keysDown.current.delete(e.code);
      changed();
    };
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
      // The listeners go away: drop the held keys so none stays pressed.
      if (keysDown.current.size > 0) {
        keysDown.current.clear();
        changed();
      }
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [keyboard, active, running]);

  const onLeft = (p: StickPos) => {
    pointerLeft.current = p;
    changed();
  };
  const onRight = (p: StickPos) => {
    pointerRight.current = p;
    changed();
  };

  const readout =
    loopState === "disarmed"
      ? "Stopped: release both sticks to fly again"
      : `Sending: ${describeCommand(loopState === "active" ? currentCommand() : null)}`;

  const disabledSticks = !running;

  return (
    <div className="flex flex-col gap-3 rounded-card border border-border bg-canvas p-3.5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap gap-2">
          <Button size="sm" variant="primary" disabled={!running} onClick={() => latest.current.onTakeOff()}>
            Take Off
          </Button>
          <Button size="sm" disabled={!running} onClick={() => emergencyNow("hold")}>
            Hold
          </Button>
          {!hideLandButton && (
            <Button size="sm" variant="danger" disabled={!running} onClick={() => emergencyNow("land")}>
              Land
            </Button>
          )}
        </div>
        <div role="radiogroup" aria-label="Speed" className="flex overflow-hidden rounded-control border border-border">
          {SPEED_OPTIONS.map((o) => (
            <button
              key={o.value}
              type="button"
              role="radio"
              aria-checked={speed === o.value}
              onClick={() => setSpeed(o.value)}
              className={clsx(
                "h-8 px-2.5 text-[12.5px] font-medium transition-colors focus-visible:outline-none focus-visible:shadow-focus-inset",
                speed === o.value ? "bg-accent text-on-accent" : "bg-raised text-secondary hover:bg-hover",
              )}
            >
              {o.label}
            </button>
          ))}
        </div>
      </div>

      <div className="flex items-center justify-around gap-3">
        <VirtualStick
          key={`l${stickEpoch}`}
          label="Left stick: climb and yaw"
          axisLabels={{ up: "Climb", down: "Descend", left: "Yaw L", right: "Yaw R" }}
          value={drawn.left}
          onChange={onLeft}
          disabled={disabledSticks}
          disabledReason={disabledSticks ? idleReason : undefined}
        />
        <VirtualStick
          key={`r${stickEpoch}`}
          label="Right stick: forward, back and strafe"
          axisLabels={{ up: "Fwd", down: "Back", left: "Left", right: "Right" }}
          value={drawn.right}
          onChange={onRight}
          disabled={disabledSticks || Boolean(rightBlockedReason)}
          disabledReason={disabledSticks ? idleReason : rightBlockedReason}
        />
      </div>

      <div
        aria-live="polite"
        className={clsx(
          "font-mono text-[12.5px] tabular-nums",
          loopState === "disarmed" ? "text-danger" : "text-secondary",
        )}
      >
        {readout}
      </div>

      {(showCameraAligned || keyboard) && (
        <div className="flex flex-wrap items-center justify-between gap-2 text-[12px] text-secondary">
          {showCameraAligned ? (
            <label className="flex items-center gap-1.5">
              <input
                type="checkbox"
                checked={showCameraAligned.checked}
                disabled={showCameraAligned.disabled}
                onChange={(e) => showCameraAligned.onChange(e.target.checked)}
              />
              Camera-aligned
            </label>
          ) : (
            <span />
          )}
          {keyboard && (
            <span className="text-muted">Keys: W/S climb · A/D yaw · arrows move · Space hold · T take off</span>
          )}
        </div>
      )}
    </div>
  );
}
