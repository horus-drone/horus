import { ArrowDown, ArrowLeft, ArrowRight, ArrowUp, RotateCcw, RotateCw } from "lucide-react";
import { useEffect, useState } from "react";
import { horusApi } from "../api";
import { cameraAlignedMove, type ScreenDirection } from "../lib/cameraAlignedMove";
import type { GrounderStatus, AutonomyStatus, SettingsTab } from "../types";
import { Button } from "./common/Button";
import { Input, StatusBadge } from "./common/Surface";
import { useToast } from "./common/Toast";
import { VisualSpotterConfig } from "./VisualSpotterConfig";

const bodyMoves: Record<ScreenDirection, Record<string, number>> = {
  forward: { forward_m: 1.5 },
  back: { forward_m: -1.5 },
  left: { right_m: -1.5 },
  right: { right_m: 1.5 },
};

interface Props {
  token: string;
  running: boolean;
  autonomyStatus?: AutonomyStatus | null;
  spectatorActive: boolean;
  spectatorHeadingReady: boolean;
  getSpectatorHeading: () => number | null;
  droneHeading?: number;
  onManualMove: (action: string, params: Record<string, unknown>) => Promise<boolean> | void;
  onHold: () => void;
  onOpenSettings: (tab?: SettingsTab) => void;
  onUpdated?: () => void;
}

const SPOTTER_PROMPT_STORAGE_KEY = "horus.manual.spotter_prompt";

export function ManualFlightPanel({
  token, running, autonomyStatus, spectatorActive, spectatorHeadingReady, getSpectatorHeading, droneHeading,
  onManualMove, onHold, onOpenSettings, onUpdated,
}: Props) {
  const [vocab, setVocab] = useState<string>(() => {
    try {
      const saved = window.localStorage.getItem(SPOTTER_PROMPT_STORAGE_KEY);
      if (saved !== null) return saved;
    } catch {
      // ignore storage errors
    }
    return "red backpack, injured person";
  });
  const [vocabBusy, setVocabBusy] = useState(false);
  const [spotNote, setSpotNote] = useState<{ ok: boolean; text: string } | null>(null);
  const [grounder, setGrounder] = useState<GrounderStatus | null>(null);
  const [grounderBusy, setGrounderBusy] = useState<"start" | "stop" | null>(null);
  const [alignWithCamera, setAlignWithCamera] = useState(true);
  const [gimbalLockBusy, setGimbalLockBusy] = useState(false);
  const toast = useToast();
  const isAutonomy = autonomyStatus?.control_system === "autonomy";
  const cameraAligned = spectatorActive && alignWithCamera;
  const canMoveHorizontally = running && (!cameraAligned || (spectatorHeadingReady && Number.isFinite(droneHeading)));

  const handleVocabChange = (next: string) => {
    setVocab(next);
    try {
      window.localStorage.setItem(SPOTTER_PROMPT_STORAGE_KEY, next);
    } catch {
      // ignore storage errors
    }
  };

  const activeGroundingProvider =
    autonomyStatus?.grounding?.provider || autonomyStatus?.grounding_provider || "agent";
  const isAgentVision = isAutonomy && activeGroundingProvider === "agent";
  const trackerLabel = autonomyStatus?.tracker === "oracle" ? "Game truth (GTA)" : "DAM4SAM (SAM 2.1)";

  const spotterSummary = (() => {
    const p = activeGroundingProvider;
    if (p === "agent") {
      return "AI Agent Vision | Direct Coords";
    }
    if (p === "local") {
      if (autonomyStatus?.local_vlm?.mode === "external") {
        const mod = autonomyStatus.local_vlm?.model || autonomyStatus.grounding?.model || "custom";
        return `Local External | ${mod}`;
      }
      const dir = autonomyStatus?.local_vlm?.model_dir || "qwen3.5-4b";
      const srv = autonomyStatus?.local_vlm?.server;
      const srvState = srv?.ready ? "ready" : srv?.running ? "loading..." : srv ? "idle" : "";
      return srvState ? `Local llama.cpp | ${dir} (${srvState})` : `Local llama.cpp | ${dir}`;
    }
    if (p === "gemini") {
      const mod = autonomyStatus?.grounding?.model || "gemini-robotics-er-2-preview";
      return `Gemini ER 2 | ${mod}`;
    }
    const mod = autonomyStatus?.grounding?.model || "moondream3.1-9B-A2B";
    return `Moondream Cloud | ${mod}`;
  })();

  const gimbalLock = Boolean(autonomyStatus?.gimbal_lock);
  const lockedTarget = autonomyStatus?.locked_target ?? null;

  const toggleGimbalLock = async (enabled: boolean) => {
    if (gimbalLockBusy) return;
    setGimbalLockBusy(true);
    try {
      const res = await horusApi.manualMove(token, "set_gimbal_lock", { enabled });
      const payload = (res.result || {}) as Record<string, unknown>;
      const message = String(payload.message || "");
      if (payload.status === "success") {
        toast.success("Gimbal lock on", message || "Camera will stay on the locked target during manual moves.");
      } else if (payload.status === "cleared") {
        toast.info("Gimbal lock released", message || "Target lock kept.");
      } else {
        toast.warning("Gimbal lock unchanged", message || `Status: ${String(payload.status || "error")}`);
      }
      onUpdated?.();
    } catch (e: unknown) {
      toast.error("Gimbal lock failed", e instanceof Error ? e.message : String(e));
    } finally {
      setGimbalLockBusy(false);
    }
  };

  const moveHorizontally = (direction: ScreenDirection) => {
    if (!cameraAligned) {
      void onManualMove("move", bodyMoves[direction]);
      return;
    }
    const cameraHeading = getSpectatorHeading();
    if (cameraHeading === null || droneHeading === undefined || !Number.isFinite(droneHeading)) return;
    void onManualMove("move", cameraAlignedMove(direction, 1.5, cameraHeading, droneHeading));
  };

  useEffect(() => {
    horusApi.getGrounder(token).then(setGrounder).catch(() => {});
  }, [token]);

  const updateVocabulary = async (clear = false) => {
    setVocabBusy(true);
    try {
      if (isAutonomy && !clear && activeGroundingProvider === "agent") {
        const trimmed = vocab.trim();
        const match = trimmed.match(/^([+-]?\d*\.?\d+)\s*[,\s]\s*([+-]?\d*\.?\d+)(?:\s*(?:,|\s)\s*(.+))?$/);
        if (!match) {
          const msg = "Enter x, y coordinates in 0..1 (e.g. 0.5, 0.5 person) or use Mission chat / MCP.";
          setSpotNote({ ok: false, text: msg });
          toast.warning("Agent coordinate format", msg);
          return;
        }
        const px = Number(match[1]);
        const py = Number(match[2]);
        const desc = (match[3] || "target").trim();
        const res = await horusApi.manualMove(token, "lock_target", {
          point: [px, py],
          description: desc,
        });
        const payload = (res.result || {}) as Record<string, unknown>;
        if (payload.status === "success") {
          const lock = (payload.lock || {}) as Record<string, unknown>;
          const dist = typeof lock.distance_m === "number" ? `${lock.distance_m.toFixed(1)} m` : "? m";
          const msg = `Locked "${String(lock.description || desc)}" at [${px}, ${py}] (${dist})`;
          setSpotNote({ ok: true, text: msg });
          toast.success("Target locked", msg);
        } else {
          const reason = String(payload.message || payload.status || "Lock failed");
          setSpotNote({ ok: false, text: reason });
          toast.warning("Lock failed", reason);
        }
        return;
      }

      const terms = clear ? [] : vocab.split(",").map((s) => s.trim()).filter(Boolean);
      const res = await horusApi.manualMove(token, "set_vocabulary", { terms });
      const payload = (res.result || {}) as Record<string, unknown>;
      if (isAutonomy) {
        if (clear) {
          setSpotNote({ ok: true, text: "Target lock cleared." });
          toast.info("Cleared target lock");
        } else if (payload.status === "success") {
          const lock = (payload.lock || {}) as Record<string, unknown>;
          const dist = typeof lock.distance_m === "number" ? `${lock.distance_m.toFixed(1)} m` : "? m";
          const desc = String(lock.description || terms.join(", "));
          const lat = typeof lock.spotter_latency_ms === "number" ? ` | ${Math.round(lock.spotter_latency_ms)} ms` : "";
          const msg = `Locked "${desc}" (${dist}${lat})`;
          setSpotNote({ ok: true, text: msg });
          toast.success("Visual Spotter locked target", msg);
        } else {
          const reason = String(payload.message || payload.status || "Target not found");
          setSpotNote({ ok: false, text: reason });
          toast.warning("Spotter miss", reason);
        }
      } else {
        setSpotNote({
          ok: true,
          text: terms.length ? `Tracking labels: ${terms.join(", ")}` : "Cleared open-vocab labels.",
        });
        toast.success("Tracked labels updated");
      }
    } catch (e: unknown) {
      const msg = e instanceof Error ? e.message : String(e);
      setSpotNote({ ok: false, text: msg });
      toast.error("Target test failed", msg);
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

      {/* Takeoff & Altitude */}
      <div className="flex flex-col gap-2 rounded-[10px] border border-border bg-canvas p-3.5">
        <span className="text-[12.5px] font-medium text-secondary">Takeoff &amp; Altitude</span>
        <div className="flex flex-wrap gap-2">
          <Button
            size="sm"
            variant="primary"
            disabled={!running}
            onClick={() => void onManualMove("take_off", { altitude_m: 2.0, ttl_s: 90 })}
          >
            Take Off (2m)
          </Button>
          <Button
            size="sm"
            disabled={!running}
            onClick={() => void onManualMove("move", { up_m: 1.0 })}
          >
            Climb +1m
          </Button>
          <Button
            size="sm"
            disabled={!running}
            onClick={() => void onManualMove("move", { up_m: -0.8 })}
          >
            Descend -0.8m
          </Button>
        </div>
      </div>

      {/* Horizontal 3x3 D-pad */}
      <div className="flex flex-col items-center gap-2 rounded-[10px] border border-border bg-canvas p-4">
        <span className="text-[12.5px] font-medium text-secondary">Horizontal Move (1.5 m step)</span>
        <label className="flex items-center gap-1.5 text-[12.5px] text-secondary">
          <input
            type="checkbox"
            checked={cameraAligned}
            disabled={!spectatorActive}
            onChange={(event) => setAlignWithCamera(event.target.checked)}
          />
          Camera-aligned
        </label>
        {isAutonomy && (
          <div className="flex flex-col items-center gap-0.5">
            <label className="flex items-center gap-1.5 text-[12.5px] text-secondary">
              <input
                type="checkbox"
                checked={gimbalLock}
                disabled={gimbalLockBusy || (!gimbalLock && !lockedTarget)}
                onChange={(event) => void toggleGimbalLock(event.target.checked)}
              />
              Gimbal lock
            </label>
            <span className="text-center text-[11.5px] text-muted">
              {gimbalLock
                ? "Camera stays on the locked target while you fly by hand. Untick to release manually."
                : lockedTarget
                  ? "Keep the camera on the locked target during manual moves."
                  : "Lock a target first (Lock section below), then enable here."}
            </span>
          </div>
        )}
        <div className="grid grid-cols-3 gap-2">
          <div />
          <Button
            size="sm"
            disabled={!canMoveHorizontally}
            onClick={() => moveHorizontally("forward")}
          >
            <ArrowUp size={14} /> Fwd
          </Button>
          <div />
          <Button
            size="sm"
            disabled={!canMoveHorizontally}
            onClick={() => moveHorizontally("left")}
          >
            <ArrowLeft size={14} /> Left
          </Button>
          <Button
            size="sm"
            variant="primary"
            disabled={!running}
            onClick={onHold}
          >
            Hold
          </Button>
          <Button
            size="sm"
            disabled={!canMoveHorizontally}
            onClick={() => moveHorizontally("right")}
          >
            Right <ArrowRight size={14} />
          </Button>
          <div />
          <Button
            size="sm"
            disabled={!canMoveHorizontally}
            onClick={() => moveHorizontally("back")}
          >
            <ArrowDown size={14} /> Back
          </Button>
          <div />
        </div>
      </div>

      {/* Heading */}
      <div className="flex flex-col gap-2 rounded-[10px] border border-border bg-canvas p-3.5">
        <span className="text-[12.5px] font-medium text-secondary">Heading</span>
        <div className="flex flex-wrap gap-2">
          <Button
            size="sm"
            disabled={!running}
            onClick={() => void onManualMove("turn", { by_deg: -45 })}
          >
            <RotateCcw size={13} /> Turn Left 45°
          </Button>
          <Button
            size="sm"
            disabled={!running}
            onClick={() => void onManualMove("turn", { by_deg: 45 })}
          >
            <RotateCw size={13} /> Turn Right 45°
          </Button>
        </div>
      </div>

      {/* Tracked Labels / Direct Visual Spotter Tester (no AI Pilot call) */}
      <div className="flex flex-col gap-3 rounded-[10px] border border-border bg-canvas p-3.5">
        <div className="flex flex-col gap-1.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="text-[12.5px] font-medium text-secondary">
              {isAgentVision
                ? `Lock by point (x, y) · ${trackerLabel}`
                : isAutonomy
                  ? "Test Visual Spotter (Open-Vocab)"
                  : "Tracked Target Labels (Open-Vocab)"}
            </span>
            <StatusBadge tone={isAutonomy ? "ok" : grounder?.running ? "ok" : "neutral"} className="!py-0.5 !text-[11px]">
              {isAutonomy
                ? spotterSummary
                : grounder?.running
                  ? `YOLO + ${grounder.backend || "grounder"}`
                  : "YOLO only"}
            </StatusBadge>
          </div>
          <div className="flex gap-2">
            <Input
              className="!h-9 flex-1 text-[13px]"
              value={vocab}
              onChange={(e) => handleVocabChange(e.target.value)}
              placeholder={
                isAgentVision
                  ? "e.g. 0.5, 0.5 person"
                  : isAutonomy
                    ? "e.g. person in red shirt"
                    : "e.g. red backpack, injured person"
              }
            />
            <Button
              size="sm"
              variant="primary"
              disabled={!running}
              loading={vocabBusy}
              onClick={() => void updateVocabulary(false)}
            >
              {isAgentVision ? "Lock Point" : isAutonomy ? "Spot & Lock" : "Update"}
            </Button>
            {isAutonomy && (
              <Button
                size="sm"
                disabled={!running || vocabBusy}
                onClick={() => void updateVocabulary(true)}
              >
                Clear
              </Button>
            )}
          </div>
          {spotNote && (
            <div
              className={`rounded-[6px] border px-2.5 py-1.5 text-[12px] ${
                spotNote.ok
                  ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300"
                  : "border-amber-500/40 bg-amber-500/10 text-amber-800 dark:text-amber-300"
              }`}
            >
              {spotNote.text}
            </div>
          )}
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-border pt-2.5 text-[12.5px]">
          {isAutonomy ? (
            <>
              <div className="flex items-center gap-2">
                <span className="font-medium text-primary">{trackerLabel} Lock</span>
                <StatusBadge
                  tone={autonomyStatus?.locked_target ? "ok" : "neutral"}
                  className="!py-0.5 !text-[11.5px]"
                >
                  {autonomyStatus?.locked_target
                    ? `#${autonomyStatus.locked_target.track_id ?? ""} ${autonomyStatus.locked_target.description || "locked"}`
                    : "Idle"}
                </StatusBadge>
              </div>
            </>
          ) : (
            <>
              <div className="flex items-center gap-2">
                <span className="font-medium text-primary">Visual Grounder</span>
                <StatusBadge tone={grounder?.running ? "ok" : "neutral"} className="!py-0.5 !text-[11.5px]">
                  {grounder?.running ? `Running${grounder.backend ? ` | ${grounder.backend}` : ""}` : "Stopped"}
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
                  onClick={() => onOpenSettings("engine")}
                >
                  Configure →
                </Button>
              </div>
            </>
          )}
        </div>

        {isAutonomy && (
          <VisualSpotterConfig
            token={token}
            initialStatus={autonomyStatus ?? null}
            onUpdated={() => onUpdated?.()}
          />
        )}
      </div>
    </div>
  );
}
