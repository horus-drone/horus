import { useEffect, useState } from "react";
import { horusApi } from "../api";
import type { Frame } from "../lib/rcSticks";
import type { DroneState, GrounderStatus, SettingsTab } from "../types";
import { Button } from "./common/Button";
import { Input, StatusBadge } from "./common/Surface";
import { useToast } from "./common/Toast";
import { GimbalPad } from "./rc/GimbalPad";
import { RcController, type EmergencySignal } from "./rc/RcController";

interface Props {
  token: string;
  running: boolean;
  spectatorActive: boolean;
  spectatorHeadingReady: boolean;
  getSpectatorHeading: () => number | null;
  droneHeading?: number;
  droneState: DroneState | null;
  onManualMove: (action: string, params: Record<string, unknown>, opts?: { quiet?: boolean }) => Promise<boolean>;
  emergency: EmergencySignal;
  onEmergency: (action: "hold" | "land" | "rth") => void;
  onOpenSettings: (tab?: SettingsTab) => void;
}

export function ManualFlightPanel({
  token, running, spectatorActive, spectatorHeadingReady, getSpectatorHeading, droneHeading, droneState,
  onManualMove, emergency, onEmergency, onOpenSettings,
}: Props) {
  const [vocab, setVocab] = useState("red backpack, injured person");
  const [vocabBusy, setVocabBusy] = useState(false);
  const [grounder, setGrounder] = useState<GrounderStatus | null>(null);
  const [grounderBusy, setGrounderBusy] = useState<"start" | "stop" | null>(null);
  const [alignWithCamera, setAlignWithCamera] = useState(true);
  const toast = useToast();
  const cameraAligned = spectatorActive && alignWithCamera;
  const headingKnown = spectatorHeadingReady && droneHeading !== undefined && Number.isFinite(droneHeading);
  const rightBlockedReason = cameraAligned && !headingKnown ? "Waiting for 3D view heading" : undefined;

  // Read at each pulse (the spectator heading ref changes without a render).
  // null = body frame; undefined = camera frame wanted but not known now (right stick sends nothing).
  const getFrame = (): Frame | undefined => {
    if (!cameraAligned) return null;
    const cameraHeadingDeg = getSpectatorHeading();
    if (
      !spectatorHeadingReady ||
      cameraHeadingDeg === null ||
      !Number.isFinite(cameraHeadingDeg) ||
      droneHeading === undefined ||
      !Number.isFinite(droneHeading)
    ) {
      return undefined;
    }
    return { cameraHeadingDeg, droneHeadingDeg: droneHeading };
  };

  useEffect(() => {
    horusApi.getGrounder(token).then(setGrounder).catch(() => {});
  }, [token]);

  const updateVocabulary = async () => {
    setVocabBusy(true);
    try {
      await onManualMove("set_vocabulary", {
        terms: vocab.split(",").map((s) => s.trim()).filter(Boolean),
      });
    } finally {
      setVocabBusy(false);
    }
  };

  const toggleGrounder = async (action: "start" | "stop") => {
    setGrounderBusy(action);
    try {
      const next =
        action === "start" ? await horusApi.startGrounder(token, "auto") : await horusApi.stopGrounder(token);
      setGrounder(next);
      toast.success(action === "start" ? "Visual Grounder started" : "Visual Grounder stopped");
    } catch (e: unknown) {
      toast.error(`Grounder ${action} failed`, e instanceof Error ? e.message : String(e));
    } finally {
      setGrounderBusy(null);
    }
  };

  return (
    <div className="flex flex-1 flex-col gap-4 overflow-y-auto p-4">
      <p className="text-[13px] text-secondary">
        Each flight command replaces the current and queued moves. Hold stops flight and locks AI flight tools.
      </p>

      <RcController
        running={running}
        active
        keyboard
        getFrame={getFrame}
        rightBlockedReason={rightBlockedReason}
        emergency={emergency}
        onCommand={(c) => onManualMove(c.action, c.params, { quiet: true })}
        onTakeOff={() => void onManualMove("take_off", { altitude_m: 2.0, ttl_s: 90 })}
        onEmergency={onEmergency}
        showCameraAligned={{
          checked: cameraAligned,
          disabled: !spectatorActive,
          onChange: setAlignWithCamera,
        }}
      />

      <div className="flex flex-col gap-2">
        <span className="text-[12.5px] font-medium text-secondary">Gimbal</span>
        <GimbalPad
          running={running}
          reportedPitchDeg={droneState?.camera_pitch_deg}
          reportedYawDeg={droneState?.camera_yaw_deg}
          onLook={(p, y) => void onManualMove("look", { pitch_deg: p, yaw_deg: y })}
        />
      </div>

      {/* Tracked Labels + Visual Grounder quick bar */}
      <div className="flex flex-col gap-3 rounded-[10px] border border-border bg-canvas p-3.5">
        <div className="flex flex-col gap-1.5">
          <span className="text-[12.5px] font-medium text-secondary">Tracked Target Labels (Open-Vocab)</span>
          <div className="flex gap-2">
            <Input
              className="!h-9 flex-1 text-[13px]"
              value={vocab}
              onChange={(e) => setVocab(e.target.value)}
              placeholder="e.g. red backpack, injured person"
            />
            <Button
              size="sm"
              variant="primary"
              disabled={!running}
              loading={vocabBusy}
              onClick={() => void updateVocabulary()}
            >
              Update
            </Button>
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-border pt-2.5 text-[12.5px]">
          <div className="flex items-center gap-2">
            <span className="font-medium text-primary">Visual Grounder</span>
            <StatusBadge tone={grounder?.running ? "ok" : "neutral"} className="!py-0.5 !text-[11.5px]">
              {grounder?.running ? `Running${grounder.backend ? ` · ${grounder.backend}` : ""}` : "Stopped"}
            </StatusBadge>
          </div>
          <div className="flex items-center gap-1.5">
            {grounder?.running ? (
              <Button
                size="sm"
                className="!h-7 !px-2.5 !text-[12px]"
                loading={grounderBusy === "stop"}
                disabled={grounderBusy !== null}
                onClick={() => void toggleGrounder("stop")}
              >
                Stop
              </Button>
            ) : (
              <Button
                size="sm"
                variant="secondary"
                className="!h-7 !px-2.5 !text-[12px]"
                loading={grounderBusy === "start"}
                disabled={grounderBusy !== null}
                onClick={() => void toggleGrounder("start")}
              >
                Start
              </Button>
            )}
            <Button
              size="sm"
              variant="ghost"
              className="!h-7 !px-2 !text-[12px]"
              onClick={() => onOpenSettings("ai")}
            >
              Configure →
            </Button>
          </div>
        </div>
      </div>
    </div>
  );
}
