import {
  CheckCircle2,
  Eye,
  EyeOff,
  KeyRound,
  PlugZap,
  RefreshCw,
  Save,
  Trash2,
  XCircle,
} from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { horusApi } from "../api";
import type {
  CapabilityItem,
  ControlSystemMode,
  EnvironmentMode,
  GroundingKeyStatus,
  GroundingKeyTestResult,
  GroundingProviderName,
  GrounderStatus,
  LocalCoordFormat,
  LocalModelsResponse,
  LocalVlmMode,
  AutonomyStatus,
  Sam2ModelSize,
} from "../types";
import { Button } from "./common/Button";
import { CapabilityRequirements } from "./common/CapabilityRequirements";
import { CopyCommand } from "./common/CopyCommand";
import { Field, Input, Section, Select, StatusBadge } from "./common/Surface";
import { useToast } from "./common/Toast";

interface Props {
  token: string;
  initialStatus?: AutonomyStatus | null;
  refreshNonce?: number;
  grounderCap?: CapabilityItem;
  onUpdated: () => void;
}

function keySourceBadge(
  status: GroundingKeyStatus | undefined,
  provider: GroundingProviderName,
): { tone: "ok" | "neutral"; label: string } {
  if (provider === "agent") return { tone: "ok", label: "Direct Agent Vision" };
  if (provider === "local") return { tone: "ok", label: "Offline / Local PC" };
  if (!status || !status.configured) return { tone: "neutral", label: "Needs setup" };
  if (status.source === "env") return { tone: "ok", label: "Configured from .env" };
  if (status.source === "ai_pilot" && provider === "gemini") {
    return { tone: "ok", label: "Configured from AI Pilot" };
  }
  return { tone: "ok", label: "Configured" };
}

export function FlightControlEngineSection({
  token,
  initialStatus = null,
  refreshNonce = 0,
  grounderCap,
  onUpdated,
}: Props) {
  const toast = useToast();
  const [status, setStatus] = useState<AutonomyStatus | null>(() => initialStatus ?? null);
  const [switchingMode, setSwitchingMode] = useState<ControlSystemMode | null>(null);
  const [switchingEnv, setSwitchingEnv] = useState<EnvironmentMode | null>(null);
  const [switchingSpotter, setSwitchingSpotter] = useState(false);
  const [switchingSam2, setSwitchingSam2] = useState(false);

  const [keyInput, setKeyInput] = useState("");
  const [showKey, setShowKey] = useState(false);
  const [savingKey, setSavingKey] = useState(false);
  const [clearingKey, setClearingKey] = useState(false);
  const [testingKey, setTestingKey] = useState(false);
  const [testResult, setTestResult] = useState<GroundingKeyTestResult | null>(null);

  // Local VLM configuration state
  const [localInfo, setLocalInfo] = useState<LocalModelsResponse | null>(null);
  const [localMode, setLocalMode] = useState<LocalVlmMode>(
    () => initialStatus?.local_vlm?.mode || "managed",
  );
  const [localModelDir, setLocalModelDir] = useState(
    () => initialStatus?.local_vlm?.model_dir || "qwen3.5-4b",
  );
  const [localBaseUrl, setLocalBaseUrl] = useState(
    () => initialStatus?.local_vlm?.base_url || "http://127.0.0.1:11434/v1",
  );
  const [localModel, setLocalModel] = useState(
    () => initialStatus?.local_vlm?.model || "qwen3.5:4b",
  );
  const [localCoordFormat, setLocalCoordFormat] = useState<LocalCoordFormat>(
    () => initialStatus?.local_vlm?.coord_format || "auto",
  );
  const [localApiKeyInput, setLocalApiKeyInput] = useState("");
  const [localSaveState, setLocalSaveState] = useState<"idle" | "saving" | "saved" | "error">("idle");
  const [refreshingModels, setRefreshingModels] = useState(false);

  const localDraftRef = useRef({
    mode: initialStatus?.local_vlm?.mode || ("managed" as LocalVlmMode),
    modelDir: initialStatus?.local_vlm?.model_dir || "qwen3.5-4b",
    baseUrl: initialStatus?.local_vlm?.base_url || "http://127.0.0.1:11434/v1",
    model: initialStatus?.local_vlm?.model || "qwen3.5:4b",
    coordFormat: initialStatus?.local_vlm?.coord_format || ("auto" as LocalCoordFormat),
    apiKey: "",
  });
  const localSaveTimerRef = useRef<number | null>(null);
  const localSavedTimerRef = useRef<number | null>(null);
  const localSaveSeqRef = useRef(0);

  const [maxSkillCalls, setMaxSkillCalls] = useState(
    () => initialStatus?.limits?.max_calls_per_skill ?? 8,
  );
  const [maxMissionCalls, setMaxMissionCalls] = useState(
    () => initialStatus?.limits?.max_calls_per_mission ?? 25,
  );
  const [reanchorCooldownS, setReanchorCooldownS] = useState(
    () => initialStatus?.limits?.reanchor_cooldown_s ?? 6,
  );
  const [verifyIntervalS, setVerifyIntervalS] = useState(
    () => initialStatus?.limits?.verify_interval_s ?? 10,
  );
  const [savingLimits, setSavingLimits] = useState(false);

  // Classic Mode Open-Vocab Grounder sidecar (unified from legacy GrounderSection)
  const [grounder, setGrounder] = useState<GrounderStatus | null>(null);
  const [grounderBackend, setGrounderBackend] = useState("auto");
  const [grounderUrl, setGrounderUrl] = useState("http://127.0.0.1:8100");
  const [grounderBusy, setGrounderBusy] = useState<"start" | "stop" | "save" | null>(null);

  const loadLocalModels = useCallback(
    (probeBaseUrl?: string) => {
      setRefreshingModels(true);
      horusApi
        .getAutonomyLocalModels(token, probeBaseUrl)
        .then((res) => {
          setLocalInfo(res);
          if (res.remote_error) {
            toast.warning("Could not fetch remote models", res.remote_error);
          }
        })
        .catch(() => {})
        .finally(() => setRefreshingModels(false));
    },
    [token, toast],
  );

  const loadStatus = useCallback(() => {
    horusApi
      .getAutonomyStatus(token)
      .then((res) => {
        setStatus(res);
        if (res.limits) {
          setMaxSkillCalls(res.limits.max_calls_per_skill ?? 8);
          setMaxMissionCalls(res.limits.max_calls_per_mission ?? 25);
          setReanchorCooldownS(res.limits.reanchor_cooldown_s ?? 6);
          setVerifyIntervalS(res.limits.verify_interval_s ?? 10);
        }
        if (res.local_vlm) {
          const nextMode = res.local_vlm.mode || "managed";
          const nextDir = res.local_vlm.model_dir || "qwen3.5-4b";
          const nextUrl = res.local_vlm.base_url || "http://127.0.0.1:11434/v1";
          const nextModel = res.local_vlm.model || "qwen3.5:4b";
          const nextFormat = res.local_vlm.coord_format || "auto";
          setLocalMode(nextMode);
          setLocalModelDir(nextDir);
          setLocalBaseUrl(nextUrl);
          setLocalModel(nextModel);
          setLocalCoordFormat(nextFormat);
          localDraftRef.current = {
            ...localDraftRef.current,
            mode: nextMode,
            modelDir: nextDir,
            baseUrl: nextUrl,
            model: nextModel,
            coordFormat: nextFormat,
          };
        }
      })
      .catch(() => {});
  }, [token]);

  useEffect(() => {
    if (status === null && initialStatus) {
      setStatus(initialStatus);
    }
  }, [initialStatus, status]);

  useEffect(() => {
    return () => {
      if (localSaveTimerRef.current !== null) window.clearTimeout(localSaveTimerRef.current);
      if (localSavedTimerRef.current !== null) window.clearTimeout(localSavedTimerRef.current);
    };
  }, []);

  useEffect(() => {
    loadStatus();
    loadLocalModels();
    horusApi.getGrounder(token).then(setGrounder).catch(() => {});
    horusApi
      .getStudioSettings(token)
      .then((v) => {
        if (v.settings.grounder_backend) setGrounderBackend(v.settings.grounder_backend);
        if (v.settings.grounder_url) setGrounderUrl(v.settings.grounder_url);
      })
      .catch(() => {});
  }, [token, refreshNonce]);

  const handleGrounderService = async (action: "start" | "stop") => {
    setGrounderBusy(action);
    try {
      const next =
        action === "start"
          ? await horusApi.startGrounder(token, grounderBackend)
          : await horusApi.stopGrounder(token);
      setGrounder(next);
      toast.success(action === "start" ? "Open-Vocab Grounder started" : "Open-Vocab Grounder stopped");
    } catch (e: unknown) {
      toast.error(`Grounder ${action} failed`, e instanceof Error ? e.message : String(e));
    } finally {
      setGrounderBusy(null);
    }
  };

  const handleSaveGrounder = async () => {
    setGrounderBusy("save");
    try {
      await horusApi.putStudioSettings(token, {
        grounder_backend: grounderBackend,
        grounder_url: grounderUrl,
      });
      onUpdated();
      toast.success("Open-Vocab Grounder settings saved");
    } catch (e: unknown) {
      toast.error("Failed to save Grounder settings", e instanceof Error ? e.message : String(e));
    } finally {
      setGrounderBusy(null);
    }
  };

  const controlSystem: ControlSystemMode | null = status?.control_system ?? null;
  const envMode: EnvironmentMode = status?.environment_mode || "indoor";
  const spotter: GroundingProviderName =
    status?.grounding_provider === "gemini"
      ? "gemini"
      : status?.grounding_provider === "local"
        ? "local"
        : status?.grounding_provider === "moondream"
          ? "moondream"
          : "agent";
  const activeKeyStatus =
    spotter === "gemini"
      ? status?.gemini_key
      : spotter === "moondream"
        ? status?.moondream_key
        : undefined;
  const badge = keySourceBadge(activeKeyStatus, spotter);
  const usesGameTruth = status?.tracker === "oracle";

  const sam2Size: Sam2ModelSize =
    status?.sam2_size === "sam2.1-hiera-tiny" || status?.sam2_size === "sam2.1-hiera-base-plus"
      ? status.sam2_size
      : "sam2.1-hiera-small";

  const handleSelectSam2Size = async (nextSize: Sam2ModelSize) => {
    if (nextSize === sam2Size || switchingSam2) return;
    setSwitchingSam2(true);
    try {
      await horusApi.putStudioSettings(token, { autonomy_sam2_size: nextSize });
      loadStatus();
      onUpdated();
      toast.success(`DAM4SAM model set to ${nextSize}`);
    } catch (e: unknown) {
      toast.error("Failed to switch SAM 2.1 model size", e instanceof Error ? e.message : String(e));
    } finally {
      setSwitchingSam2(false);
    }
  };

  const handleSelectEngine = async (mode: ControlSystemMode) => {
    if (controlSystem === null || mode === controlSystem || switchingMode !== null) return;
    setSwitchingMode(mode);
    try {
      const res = await horusApi.setAutonomyMode(token, { control_system: mode });
      loadStatus();
      onUpdated();
      toast.success(
        mode === "autonomy"
          ? "Switched to Autonomous Vision Mode"
          : "Switched to Classic Agent Mode",
        res.autonomy?.error || undefined,
      );
    } catch (e: unknown) {
      toast.error("Failed to switch flight control engine", e instanceof Error ? e.message : String(e));
    } finally {
      setSwitchingMode(null);
    }
  };

  const handleSelectEnv = async (mode: EnvironmentMode) => {
    if (mode === envMode || switchingEnv !== null) return;
    setSwitchingEnv(mode);
    try {
      await horusApi.setAutonomyMode(token, { environment_mode: mode });
      loadStatus();
      onUpdated();
      toast.success(`Environment set to ${mode === "indoor" ? "Indoor" : "Outdoor"}`);
    } catch (e: unknown) {
      toast.error("Failed to update environment mode", e instanceof Error ? e.message : String(e));
    } finally {
      setSwitchingEnv(null);
    }
  };

  const handleSelectSpotter = async (nextProvider: GroundingProviderName) => {
    if (nextProvider === spotter || switchingSpotter) return;
    setSwitchingSpotter(true);
    setKeyInput("");
    setShowKey(false);
    setTestResult(null);
    try {
      await horusApi.putStudioSettings(token, {
        autonomy_grounding_provider: nextProvider,
      });
      loadStatus();
      onUpdated();
      const label =
        nextProvider === "agent"
          ? "AI Agent Vision (Direct Coordinates)"
          : nextProvider === "moondream"
            ? "Moondream Cloud"
            : nextProvider === "gemini"
              ? "Gemini Robotics-ER 2"
              : "Local Model (PC)";
      toast.success(`Visual Spotter set to ${label}`);
    } catch (e: unknown) {
      toast.error("Failed to switch Visual Spotter", e instanceof Error ? e.message : String(e));
    } finally {
      setSwitchingSpotter(false);
    }
  };

  const handleSaveKey = async () => {
    if (!keyInput.trim() || spotter === "local" || spotter === "agent") return;
    setSavingKey(true);
    try {
      const res = await horusApi.saveAutonomyKey(token, keyInput.trim(), spotter);
      const savedStatus = spotter === "gemini" ? res.gemini_key : res.moondream_key;
      setKeyInput("");
      setShowKey(false);
      setTestResult(null);
      loadStatus();
      onUpdated();
      toast.success(
        `${spotter === "moondream" ? "Moondream" : "Gemini"} Vision API key saved`,
        savedStatus?.masked_key || undefined,
      );
    } catch (e: unknown) {
      toast.error("Failed to save Visual Spotter key", e instanceof Error ? e.message : String(e));
    } finally {
      setSavingKey(false);
    }
  };

  const handleClearKey = async () => {
    if (spotter === "local" || spotter === "agent") return;
    setClearingKey(true);
    try {
      await horusApi.saveAutonomyKey(token, null, spotter);
      setKeyInput("");
      setTestResult(null);
      loadStatus();
      onUpdated();
      toast.info(`${spotter === "moondream" ? "Moondream" : "Gemini"} Vision API key cleared`);
    } catch (e: unknown) {
      toast.error("Failed to clear Visual Spotter key", e instanceof Error ? e.message : String(e));
    } finally {
      setClearingKey(false);
    }
  };

  const persistLocalSpotter = useCallback(
    async (
      overrides?: Partial<{
        mode: LocalVlmMode;
        modelDir: string;
        baseUrl: string;
        model: string;
        coordFormat: LocalCoordFormat;
        apiKey: string;
      }>,
    ) => {
      if (localSaveTimerRef.current !== null) {
        window.clearTimeout(localSaveTimerRef.current);
        localSaveTimerRef.current = null;
      }
      const next = {
        ...localDraftRef.current,
        ...overrides,
      };
      localDraftRef.current = next;
      const seq = ++localSaveSeqRef.current;
      setLocalSaveState("saving");
      try {
        const apiKeyTrimmed = next.apiKey.trim();
        const payload: Record<string, unknown> = {
          autonomy_grounding_provider: "local",
          autonomy_local_mode: next.mode,
          autonomy_local_model_dir: next.modelDir,
          autonomy_local_base_url: next.baseUrl.trim() || "http://127.0.0.1:11434/v1",
          autonomy_local_model: next.model.trim() || "qwen3.5:4b",
          autonomy_local_coord_format: next.coordFormat,
        };
        if (apiKeyTrimmed) {
          payload.secrets = { AUTONOMY_LOCAL_API_KEY: apiKeyTrimmed };
        }
        await horusApi.putStudioSettings(token, payload);
        if (seq !== localSaveSeqRef.current) return;
        if (apiKeyTrimmed && localDraftRef.current.apiKey.trim() === apiKeyTrimmed) {
          localDraftRef.current.apiKey = "";
          setLocalApiKeyInput("");
        }
        setTestResult(null);
        setLocalSaveState("saved");
        if (localSavedTimerRef.current !== null) window.clearTimeout(localSavedTimerRef.current);
        localSavedTimerRef.current = window.setTimeout(() => {
          setLocalSaveState((prev) => (prev === "saved" ? "idle" : prev));
        }, 2000);
        loadStatus();
        loadLocalModels();
        onUpdated();
      } catch (e: unknown) {
        if (seq === localSaveSeqRef.current) {
          setLocalSaveState("error");
        }
        toast.error("Failed to save local spotter settings", e instanceof Error ? e.message : String(e));
      }
    },
    [token, loadStatus, loadLocalModels, onUpdated, toast],
  );

  const scheduleLocalSave = (
    overrides?: Partial<{
      mode: LocalVlmMode;
      modelDir: string;
      baseUrl: string;
      model: string;
      coordFormat: LocalCoordFormat;
      apiKey: string;
    }>,
    delayMs = 500,
  ) => {
    if (overrides) {
      localDraftRef.current = { ...localDraftRef.current, ...overrides };
    }
    if (localSaveTimerRef.current !== null) {
      window.clearTimeout(localSaveTimerRef.current);
    }
    localSaveTimerRef.current = window.setTimeout(() => {
      localSaveTimerRef.current = null;
      void persistLocalSpotter();
    }, delayMs);
  };

  const flushLocalSave = async () => {
    if (localSaveTimerRef.current !== null) {
      window.clearTimeout(localSaveTimerRef.current);
      localSaveTimerRef.current = null;
      await persistLocalSpotter();
    }
  };

  const handleTestKey = async () => {
    await flushLocalSave();
    setTestingKey(true);
    setTestResult(null);
    try {
      const extra =
        spotter === "local"
          ? {
              local_mode: localMode,
              local_model_dir: localModelDir,
              ...(localMode === "external"
                ? {
                    base_url: localBaseUrl.trim() || "http://127.0.0.1:11434/v1",
                    model: localModel.trim() || "qwen3.5:4b",
                  }
                : {}),
              coord_format: localCoordFormat,
            }
          : undefined;
      const override = spotter === "local" ? localApiKeyInput.trim() || undefined : keyInput.trim() || undefined;
      const res = await horusApi.testGroundingKey(token, spotter, override, extra);
      setTestResult(res);
      if (res.ok) {
        toast.success(`Connected (${res.latency_ms} ms)`, res.detail || res.model);
      } else {
        toast.warning("Connection test failed", res.error || res.error_kind || "Error");
      }
    } catch (e: unknown) {
      toast.error("Connection test failed", e instanceof Error ? e.message : String(e));
    } finally {
      setTestingKey(false);
    }
  };

  const handleSaveLimits = async () => {
    setSavingLimits(true);
    try {
      await horusApi.putStudioSettings(token, {
        autonomy_max_calls_per_skill: maxSkillCalls,
        autonomy_max_calls_per_mission: maxMissionCalls,
        autonomy_reanchor_cooldown_s: reanchorCooldownS,
        autonomy_verify_interval_s: verifyIntervalS,
      });
      loadStatus();
      onUpdated();
      toast.success("Autonomous Vision limits saved");
    } catch (e: unknown) {
      toast.error("Failed to save Autonomous Vision limits", e instanceof Error ? e.message : String(e));
    } finally {
      setSavingLimits(false);
    }
  };

  const readinessItems = status?.readiness?.items || [];
  const allPrereqsReady = Boolean(status?.readiness?.ready ?? true);
  const rangeActive = status?.obstacle_source === "rangefinder";
  const discoveredDirs = localInfo?.discovered_local_dirs || [];
  const selectedDirInfo = discoveredDirs.find((d) => d.folder === localModelDir) || discoveredDirs[0];
  const remoteModels = localInfo?.remote_models || [];

  return (
    <div id="settings-engine" className="scroll-mt-20 flex flex-col gap-6">
      <Section
        title="Flight Control Engine"
        description="How the drone is flown underneath whichever AI is in charge (the built-in pilot or an external MCP agent). Classic Mode flies one move at a time under direct AI control. Autonomous Vision Mode locks onto a target and closes the distance itself, using the Visual Spotter and tracker configured below. This choice is separate from the AI provider settings in AI Pilot."
        action={
          <StatusBadge tone={controlSystem === "autonomy" ? "ok" : "neutral"}>
            {controlSystem === null
              ? "Loading..."
              : controlSystem === "autonomy"
                ? "Autonomous Vision Active"
                : "Classic Mode Active"}
          </StatusBadge>
        }
      >
        <div className="flex flex-col gap-5 rounded-card border border-border bg-surface p-5">
          <div>
            <h3 className="text-[14px] font-semibold text-primary">Flight mode</h3>
            <p className="mt-1 text-[12.5px] text-secondary">
              Pick one mode below. You can switch any time; the new mode applies to the next mission.
            </p>
          </div>
          <div className="grid gap-4 md:grid-cols-2">
            {/* Classic Agent Mode Card */}
            <button
              type="button"
              onClick={() => void handleSelectEngine("classic")}
              disabled={controlSystem === null || switchingMode !== null}
              className={`flex flex-col items-start gap-2.5 rounded-card border p-4 text-left transition-colors ${
                controlSystem === null ? "cursor-wait opacity-80" : "cursor-pointer"
              } ${
                controlSystem === "classic"
                  ? "border-accent bg-canvas ring-1 ring-accent"
                  : "border-border bg-canvas hover:border-border-strong"
              }`}
            >
              <div className="flex w-full items-center justify-between gap-2">
                <span className="text-[15px] font-semibold text-primary">Classic Agent Mode</span>
                <StatusBadge tone={controlSystem === "classic" ? "ok" : "neutral"}>
                  {controlSystem === null
                    ? "Loading..."
                    : switchingMode === "classic"
                      ? "Switching..."
                      : controlSystem === "classic"
                        ? "Selected"
                        : "Select"}
                </StatusBadge>
              </div>
              <p className="text-[13px] leading-relaxed text-secondary">
                Turn-based discrete control. The AI inspects one frame at a time and commands single
                atomic moves (`take_off`, `goto`, `move`, `turn`, `look`), using optional YOLOv8n + OSNet.
              </p>
              <div className="flex flex-wrap gap-1.5 pt-1">
                <span className="rounded-mark bg-surface px-2 py-0.5 text-[11px] font-medium text-secondary">
                  Step-by-Step Control
                </span>
                <span className="rounded-mark bg-surface px-2 py-0.5 text-[11px] font-medium text-emerald-600 dark:text-emerald-400">
                  0 GB GPU VRAM
                </span>
                <span className="rounded-mark bg-surface px-2 py-0.5 text-[11px] font-medium text-secondary">
                  CPU Compatible
                </span>
              </div>
              <div className="text-[11.5px] text-muted">
                Best for lightweight CPU hosts or explicit turn-by-turn waypoint execution without continuous visual servoing.
              </div>
            </button>

            {/* Autonomous Vision Mode Mode Card */}
            <button
              type="button"
              onClick={() => void handleSelectEngine("autonomy")}
              disabled={controlSystem === null || switchingMode !== null || !allPrereqsReady}
              className={`flex flex-col items-start gap-2.5 rounded-card border p-4 text-left transition-colors ${
                controlSystem === null
                  ? "cursor-wait opacity-80"
                  : !allPrereqsReady
                    ? "opacity-60 cursor-not-allowed"
                    : "cursor-pointer"
              } ${
                controlSystem === "autonomy"
                  ? "border-accent bg-canvas ring-1 ring-accent"
                  : "border-border bg-canvas hover:border-border-strong"
              }`}
            >
              <div className="flex w-full items-center justify-between gap-2">
                <span className="text-[15px] font-semibold text-primary">
                  Autonomous Vision Mode
                </span>
                <StatusBadge tone={controlSystem === "autonomy" ? "ok" : "neutral"}>
                  {controlSystem === null
                    ? "Loading..."
                    : switchingMode === "autonomy"
                      ? "Loading..."
                      : controlSystem === "autonomy"
                        ? "Selected"
                        : "Select"}
                </StatusBadge>
              </div>
              <p className="text-[13px] leading-relaxed text-secondary">
                {usesGameTruth ? (
                  <>Find and follow targets using GTA's visible objects and their distances. Range sensors help avoid obstacles.</>
                ) : (
                  <>
                    One-shot target spotting and click-to-fly travel backed by a 20 Hz ArduCopter GUIDED
                    flight and safety loop. Spot a target or landmark once and HORUS tracks it on GPU
                    with DAM4SAM (SAM 2.1), fuses periodic Depth Anything V2 with 20 Hz ToF rangefinding,
                    stabilizes the gimbal in world frame, and flies `approach_target`, `follow_target`,
                    or `orbit_target` smoothly.
                  </>
                )}
              </p>
              <div className="flex flex-wrap gap-1.5 pt-1">
                <span className="rounded-mark bg-surface px-2 py-0.5 text-[11px] font-medium text-accent">
                  20 Hz Flight Loop
                </span>
                <span className="rounded-mark bg-surface px-2 py-0.5 text-[11px] font-medium text-secondary">
                  {usesGameTruth ? "Game truth (GTA)" : "SAM 2.1 + Depth V2"}
                </span>
                {!usesGameTruth && (
                  <span className="rounded-mark bg-surface px-2 py-0.5 text-[11px] font-medium text-emerald-600 dark:text-emerald-400">
                    &lt; 3 GB VRAM (GPU)
                  </span>
                )}
              </div>
              <div className="text-[11.5px] text-muted">
                Best for smooth obstacle-aware approaches, continuous target tracking, and natural-language exploration.
              </div>
            </button>
          </div>

          {!allPrereqsReady && (
            <div className="rounded-control border border-amber-500/40 bg-amber-500/10 px-3.5 py-2.5 text-[12.5px] text-amber-800 dark:text-amber-300">
              Autonomous Vision Mode prerequisites are incomplete. Check the readiness checklist below before enabling it.
            </div>
          )}

        </div>

          {controlSystem === "autonomy" && (
            <div className="mt-4 flex flex-col gap-4">
              {/* Visual Spotter (own card) */}
              <div className="flex flex-col gap-3 rounded-card border border-border bg-surface p-5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <KeyRound size={15} className="text-secondary" />
                    <span className="text-[14px] font-semibold text-primary">
                      Visual Spotter (Target Grounding)
                    </span>
                  </div>
                  <StatusBadge tone={badge.tone}>{badge.label}</StatusBadge>
                </div>
                <p className="text-[12.5px] text-secondary">
                  Who finds the target in Autonomous Vision Mode, and how its position is
                  measured. The AI agent itself is recommended; cloud and local spotters are
                  optional alternatives.
                </p>

                <div className="flex flex-col gap-2">
                  <Field label="Target Grounding Mode">
                    <Select
                      value={spotter}
                      disabled={switchingSpotter}
                      onChange={(e) => {
                        const v = e.target.value;
                        void handleSelectSpotter(
                          v === "gemini"
                            ? "gemini"
                            : v === "local"
                              ? "local"
                              : v === "moondream"
                                ? "moondream"
                                : "agent",
                        );
                      }}
                    >
                      <option value="agent">AI Agent Vision (Recommended, Direct Coordinates)</option>
                      <option value="moondream">Moondream Cloud (Optional Spotter)</option>
                      <option value="gemini">Gemini Robotics-ER 2 (Optional Spotter)</option>
                      <option value="local">Local VLM (PC, Optional Spotter)</option>
                    </Select>
                  </Field>
                  <div className="text-[12.5px] text-secondary">
                    {spotter === "agent"
                      ? usesGameTruth
                        ? "Your multimodal AI Pilot or external MCP agent inspects clean 0.0..1.0 coordinate frames and locks GTA game-truth entities via lock_target()."
                        : "Your multimodal AI Pilot or external MCP agent inspects clean 0.0..1.0 coordinate frames and locks DAM4SAM (SAM 2.1) + Depth Anything V2 directly via lock_target()."
                      : spotter === "moondream"
                        ? "Uses Moondream Cloud (moondream3.1-9B-A2B) for 756px tiled /detect, /point fallback, and spatial-ref verify."
                        : spotter === "gemini"
                          ? "Uses Google gemini-robotics-er-2-preview (v1beta Interactions API) for bounding-box and [y, x] spotting."
                          : "Runs fully offline on this PC via built-in llama-server (./models/local_vlm/) or an external server (Ollama / LM Studio)."}
                  </div>
                </div>

                {usesGameTruth ? (
                  <Field label="Target Tracker">
                    <p className="text-[13px] font-medium text-primary">Game truth (GTA)</p>
                  </Field>
                ) : (
                  <div className="flex flex-col gap-2">
                    <Field label="SAM 2.1 Tracker Model">
                      <Select
                        value={sam2Size}
                        disabled={switchingSam2}
                        onChange={(e) => {
                          const v = e.target.value;
                          void handleSelectSam2Size(
                            v === "sam2.1-hiera-tiny" || v === "sam2.1-hiera-base-plus"
                              ? v
                              : "sam2.1-hiera-small",
                          );
                        }}
                      >
                        <option value="sam2.1-hiera-tiny">sam2.1-hiera-tiny (Fastest)</option>
                        <option value="sam2.1-hiera-small">sam2.1-hiera-small (Recommended Default)</option>
                        <option value="sam2.1-hiera-base-plus">sam2.1-hiera-base-plus (Highest Accuracy)</option>
                      </Select>
                    </Field>
                    <div className="text-[12.5px] text-secondary">
                      DAM4SAM runs SAM 2.1 mask propagation with Distractor-Aware and Recent Appearance
                      memory and pauses cleanly when a target leaves the camera view.
                    </div>
                  </div>
                )}

                {spotter === "agent" ? (
                  <div className="flex flex-col gap-2 rounded-control border border-border bg-canvas px-4 py-3 text-[12.5px] text-secondary">
                    <div className="font-medium text-primary">Direct Agent Coordinate Grounding Active</div>
                    <p>
                      Snapshots from <code className="font-mono text-primary">capture_snapshot</code>,{" "}
                      <code className="font-mono text-primary">yaw_and_scan</code>, and{" "}
                      <code className="font-mono text-primary">scan_candidates</code> include a{" "}
                      <code className="font-mono text-primary">0.0..1.0</code> coordinate frame. The
                      returned image is clean, with no grid, numbers, border or padding, so the agent
                      clicks the exact image it sees. The
                      find flow is <code className="font-mono text-primary">lock_target(point=[x, y],
                      frame_id=..., coord_space="norm")</code> then{" "}
                      <code className="font-mono text-primary">approach_target(track_id=...)</code>.
                      {usesGameTruth
                        ? " In GTA game-truth mode, you can also lock using a candidate ID from the snapshot."
                        : (
                          <>
                            {" "}DAM4SAM (SAM 2.1) segments and tracks the mask across view changes while Depth Anything V2
                            samples metric distance inside the eroded mask; a point that does not confirm a mask,
                            or a mask only a few pixels wide, returns{" "}
                            <code className="font-mono text-primary">no_lock</code> and flies nothing.
                          </>
                        )}
                    </p>
                  </div>
                ) : spotter === "local" ? (
                  <div className="flex flex-col gap-4 rounded-control border border-border bg-canvas p-4">
                    <div className="flex flex-wrap items-center justify-between gap-3">
                      <div className="inline-flex horus-toolbar border border-border bg-surface p-1">
                        <button
                          type="button"
                          onClick={() => {
                            setLocalMode("managed");
                            void persistLocalSpotter({ mode: "managed" });
                          }}
                          className={`px-3 py-1.5 text-[12.5px] font-medium transition-colors cursor-pointer ${
                            localMode === "managed"
                              ? "bg-accent text-on-accent shadow-xs"
                              : "text-secondary hover:text-primary"
                          }`}
                        >
                          Built-in llama.cpp (models/local_vlm/)
                        </button>
                        <button
                          type="button"
                          onClick={() => {
                            setLocalMode("external");
                            void persistLocalSpotter({ mode: "external" });
                          }}
                          className={`px-3 py-1.5 text-[12.5px] font-medium transition-colors cursor-pointer ${
                            localMode === "external"
                              ? "bg-accent text-on-accent shadow-xs"
                              : "text-secondary hover:text-primary"
                          }`}
                        >
                          External Server (Ollama / llama-server)
                        </button>
                      </div>

                      <div className="flex flex-wrap items-center gap-2 text-[12px]">
                        <StatusBadge tone={localInfo?.llama_server_ready ? "ok" : "neutral"}>
                          {localInfo?.llama_server_ready ? "llama-server ready" : "llama-server missing"}
                        </StatusBadge>
                        {status?.local_vlm?.server?.running && (
                          <StatusBadge tone="ok">Running on :{status.local_vlm.server.port}</StatusBadge>
                        )}
                      </div>
                    </div>

                    {localMode === "managed" ? (
                      <div className="flex flex-col gap-3">
                        <div className="grid gap-4 md:grid-cols-2">
                          <Field label="Local Model Folder" hint="auto-detected in ./models/local_vlm/">
                            <Select
                              value={localModelDir}
                              onChange={(e) => {
                                const nextDir = e.target.value;
                                setLocalModelDir(nextDir);
                                void persistLocalSpotter({ modelDir: nextDir });
                              }}
                            >
                              {discoveredDirs.length === 0 ? (
                                <option value={localModelDir}>{localModelDir} (not installed)</option>
                              ) : (
                                discoveredDirs.map((d) => (
                                  <option key={d.folder} value={d.folder}>
                                    {d.folder} ({d.size_mb} MB{d.mmproj_missing ? ", missing mmproj" : ""})
                                  </option>
                                ))
                              )}
                            </Select>
                          </Field>
                          <Field label="Coordinate Format">
                            <Select
                              value={localCoordFormat}
                              onChange={(e) => {
                                const nextFormat = e.target.value as LocalCoordFormat;
                                setLocalCoordFormat(nextFormat);
                                void persistLocalSpotter({ coordFormat: nextFormat });
                              }}
                            >
                              <option value="auto">Auto (Recommended)</option>
                              <option value="xyxy">XYXY (Qwen)</option>
                              <option value="yxyx">YXYX (Gemma / Gemini)</option>
                            </Select>
                          </Field>
                        </div>

                        {selectedDirInfo ? (
                          <div className="flex flex-wrap items-center justify-between gap-2 rounded-chip border border-border bg-surface px-3 py-2 text-[12px]">
                            <span className="font-mono text-primary">
                              llama.cpp (managed :8081) | GGUF: {selectedDirInfo.model_file} | mmproj:{" "}
                              {selectedDirInfo.mmproj_file || "MISSING"}
                            </span>
                            <StatusBadge tone={selectedDirInfo.ready ? "ok" : "warn"}>
                              {selectedDirInfo.ready ? "GGUF + mmproj ready" : "Missing mmproj*.gguf"}
                            </StatusBadge>
                          </div>
                        ) : null}

                        {(!selectedDirInfo?.ready || !localInfo?.llama_server_ready) && (
                          <div className="rounded-chip border border-border bg-surface px-3 py-2 text-[12px] text-secondary">
                            Built-in mode uses <code className="font-mono text-primary">llama.cpp</code> (
                            <code className="font-mono text-primary">llama-server</code>) exclusively. Run:{" "}
                            <code className="font-mono text-primary">
                              horus setup --local-vlm qwen3.5-4b
                            </code>
                          </div>
                        )}
                      </div>
                    ) : (
                      <div className="flex flex-col gap-3">
                        <div className="flex flex-wrap items-center gap-2 text-[12px]">
                          <span className="text-muted">Quick presets:</span>
                          <button
                            type="button"
                            onClick={() => {
                              const preset = "http://127.0.0.1:11434/v1";
                              setLocalBaseUrl(preset);
                              void persistLocalSpotter({ baseUrl: preset });
                            }}
                            className="rounded-chip border border-border bg-surface px-2.5 py-1 text-secondary hover:text-primary cursor-pointer"
                          >
                            Ollama :11434
                          </button>
                          <button
                            type="button"
                            onClick={() => {
                              const preset = "http://127.0.0.1:8080/v1";
                              setLocalBaseUrl(preset);
                              void persistLocalSpotter({ baseUrl: preset });
                            }}
                            className="rounded-chip border border-border bg-surface px-2.5 py-1 text-secondary hover:text-primary cursor-pointer"
                          >
                            llama-server :8080
                          </button>
                        </div>

                        <div className="grid gap-4 md:grid-cols-2">
                          <Field label="Server Base URL" hint="OpenAI /v1 endpoint">
                            <Input
                              value={localBaseUrl}
                              onChange={(e) => {
                                const nextUrl = e.target.value;
                                setLocalBaseUrl(nextUrl);
                                scheduleLocalSave({ baseUrl: nextUrl }, 500);
                              }}
                              onBlur={() => void flushLocalSave()}
                              placeholder="http://127.0.0.1:11434/v1"
                            />
                          </Field>
                          <Field label="Model ID" hint="must support vision image_url">
                            <div className="flex items-center gap-2">
                              <Input
                                list="horus-local-remote-models"
                                value={localModel}
                                onChange={(e) => {
                                  const nextModel = e.target.value;
                                  setLocalModel(nextModel);
                                  scheduleLocalSave({ model: nextModel }, 500);
                                }}
                                onBlur={() => void flushLocalSave()}
                                placeholder="qwen3.5:4b"
                              />
                              <Button
                                size="sm"
                                loading={refreshingModels}
                                onClick={() => loadLocalModels(localBaseUrl.trim() || undefined)}
                              >
                                <RefreshCw size={13} /> Refresh Models
                              </Button>
                            </div>
                            <datalist id="horus-local-remote-models">
                              {remoteModels.map((m) => (
                                <option key={m} value={m} />
                              ))}
                            </datalist>
                          </Field>
                        </div>

                        <div className="grid gap-4 md:grid-cols-2">
                          <Field label="Coordinate Format">
                            <Select
                              value={localCoordFormat}
                              onChange={(e) => {
                                const nextFormat = e.target.value as LocalCoordFormat;
                                setLocalCoordFormat(nextFormat);
                                void persistLocalSpotter({ coordFormat: nextFormat });
                              }}
                            >
                              <option value="auto">Auto (Recommended)</option>
                              <option value="xyxy">XYXY (Qwen)</option>
                              <option value="yxyx">YXYX (Gemma / Gemini)</option>
                            </Select>
                          </Field>
                          <Field
                            label="Bearer API Key (Optional)"
                            hint={
                              status?.local_vlm?.api_key_configured
                                ? `saved (${status.local_vlm.api_key_hint || "****"})`
                                : "leave blank for Ollama / llama-server"
                            }
                          >
                            <Input
                              type="password"
                              value={localApiKeyInput}
                              onChange={(e) => {
                                const nextKey = e.target.value;
                                setLocalApiKeyInput(nextKey);
                                scheduleLocalSave({ apiKey: nextKey }, 500);
                              }}
                              onBlur={() => void flushLocalSave()}
                              placeholder="Optional server token"
                            />
                          </Field>
                        </div>
                      </div>
                    )}

                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="text-[12px] text-muted">
                        {localSaveState === "saving"
                          ? "Saving..."
                          : localSaveState === "saved"
                            ? "Saved"
                            : localSaveState === "error"
                              ? "Save failed"
                              : ""}
                      </span>
                      <Button loading={testingKey} onClick={() => void handleTestKey()}>
                        <PlugZap size={14} /> Test Connection
                      </Button>
                    </div>
                  </div>
                ) : (
                  <>
                    {spotter === "moondream" ? (
                      <p className="text-[12.5px] text-secondary">
                        Needed for `locate_and_lock` and mid-flight verification. Does not affect AI Pilot
                        provider keys. Default key env: <code className="font-mono">MOONDREAM_API_KEY</code>.
                      </p>
                    ) : (
                      <p className="text-[12.5px] text-secondary">
                        Needed for `locate_and_lock` and mid-flight verification with Gemini Robotics-ER 2.
                        Can reuse AI Pilot <code className="font-mono">GEMINI_API_KEY</code> or use a dedicated key.
                      </p>
                    )}

                    {activeKeyStatus?.configured && activeKeyStatus.masked_key && (
                      <div className="flex flex-wrap items-center justify-between gap-2 rounded-control border border-border bg-canvas px-3 py-2 text-[12.5px]">
                        <span className="font-mono text-primary">
                          Saved {spotter === "moondream" ? "Moondream" : "Gemini"} key: {activeKeyStatus.masked_key}
                        </span>
                        <span className="text-muted">Source: {activeKeyStatus.source}</span>
                      </div>
                    )}

                    <div className="flex flex-wrap items-end gap-2">
                      <div className="min-w-[260px] flex-1">
                        <Field
                          label={spotter === "moondream" ? "Moondream API Key" : "Gemini Vision API Key"}
                          hint={spotter === "moondream" ? "saved to .env as MOONDREAM_API_KEY" : "saved to .env as GEMINI_API_KEY"}
                        >
                          <div className="relative flex items-center">
                            <Input
                              type={showKey ? "text" : "password"}
                              value={keyInput}
                              onChange={(e) => setKeyInput(e.target.value)}
                              placeholder={
                                activeKeyStatus?.configured
                                  ? "Paste new key to replace saved key"
                                  : spotter === "moondream"
                                    ? "Paste Moondream API key"
                                    : "Paste AIza... Gemini key"
                              }
                              className="pr-9"
                            />
                            <button
                              type="button"
                              onClick={() => setShowKey((v) => !v)}
                              aria-label={showKey ? "Hide API key" : "Show API key"}
                              className="absolute right-2.5 text-muted hover:text-primary cursor-pointer"
                            >
                              {showKey ? <EyeOff size={15} /> : <Eye size={15} />}
                            </button>
                          </div>
                        </Field>
                      </div>
                      <Button
                        variant="primary"
                        loading={savingKey}
                        disabled={!keyInput.trim()}
                        onClick={() => void handleSaveKey()}
                      >
                        <Save size={14} /> Save Key
                      </Button>
                      <Button
                        loading={testingKey}
                        disabled={!keyInput.trim() && !activeKeyStatus?.configured}
                        onClick={() => void handleTestKey()}
                      >
                        <PlugZap size={14} /> Test Connection
                      </Button>
                      {activeKeyStatus?.configured && (
                        <Button loading={clearingKey} onClick={() => void handleClearKey()}>
                          <Trash2 size={14} /> Clear
                        </Button>
                      )}
                    </div>
                  </>
                )}

                {testResult && (
                  <div
                    className={`rounded-control border px-3.5 py-2.5 text-[12.5px] ${
                      testResult.ok
                        ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300"
                        : "border-red-500/40 bg-red-500/10 text-red-700 dark:text-red-300"
                    }`}
                  >
                    {testResult.ok ? (
                      <span>
                        Connected to <strong className="font-mono">{testResult.model}</strong> in{" "}
                        <strong>{testResult.latency_ms} ms</strong>.
                        {testResult.detail ? ` ${testResult.detail}` : ""}
                      </span>
                    ) : (
                      <span>
                        <strong>{testResult.error_kind || "Error"}:</strong> {testResult.error}
                      </span>
                    )}
                  </div>
                )}

                {spotter === "moondream" && (
                  <div className="rounded-control border border-border bg-canvas px-3.5 py-2.5 text-[12.5px] text-secondary">
                    <div className="font-medium text-primary">How to get a Moondream Cloud key</div>
                    <ol className="mt-2 list-decimal space-y-1 pl-5">
                      <li>Sign in at <code className="font-mono">console.moondream.ai</code>.</li>
                      <li>Open API Keys and create a new token.</li>
                      <li>Paste the key above and click <strong>Save Key</strong>.</li>
                      <li>Click <strong>Test Connection</strong> to verify access to <code className="font-mono">moondream3.1-9B-A2B</code>.</li>
                    </ol>
                  </div>
                )}

                {spotter === "gemini" && (
                  <div className="rounded-control border border-border bg-canvas px-3.5 py-2.5 text-[12.5px] text-secondary">
                    <div className="font-medium text-primary">How to get a Gemini Robotics-ER 2 key</div>
                    <ol className="mt-2 list-decimal space-y-1 pl-5">
                      <li>Open Google AI Studio and create a key for your project.</li>
                      <li>Paste it into <strong>Gemini Vision API Key</strong> above (or AI Pilot Settings).</li>
                      <li>Click <strong>Test Connection</strong> to verify <code className="font-mono">gemini-robotics-er-2-preview</code> on <code className="font-mono">v1beta</code>.</li>
                      <li>If you see <strong>restricted_key</strong> (HTTP 403), allow Generative Language API in Cloud Console.</li>
                    </ol>
                  </div>
                )}
              </div>

              {/* Sub-section 2: Environment Mode */}
              <div className="flex flex-col gap-2.5 rounded-card border border-border bg-surface p-5">
                <span className="text-[14px] font-semibold text-primary">Environment Profile</span>
                <p className="text-[12.5px] text-secondary">
                  Flight limits tuned for the space. Indoor is slower with earlier obstacle
                  braking for tight rooms; Outdoor allows faster flight in open space.
                </p>
                <div className="grid gap-3 sm:grid-cols-2">
                  <button
                    type="button"
                    disabled={switchingEnv !== null}
                    onClick={() => void handleSelectEnv("indoor")}
                    className={`rounded-control border p-3.5 text-left transition-colors cursor-pointer ${
                      envMode === "indoor"
                        ? "border-accent bg-canvas ring-1 ring-accent"
                        : "border-border bg-canvas hover:border-border-strong"
                    }`}
                  >
                    <div className="text-[13.5px] font-semibold text-primary">Indoor</div>
                    <div className="mt-0.5 text-[12.5px] text-secondary">
                      Small rooms &amp; tight spaces, 0.6 m/s limit, 1.2 m obstacle brake
                    </div>
                  </button>
                  <button
                    type="button"
                    disabled={switchingEnv !== null}
                    onClick={() => void handleSelectEnv("outdoor")}
                    className={`rounded-control border p-3.5 text-left transition-colors cursor-pointer ${
                      envMode === "outdoor"
                        ? "border-accent bg-canvas ring-1 ring-accent"
                        : "border-border bg-canvas hover:border-border-strong"
                    }`}
                  >
                    <div className="text-[13.5px] font-semibold text-primary">Outdoor</div>
                    <div className="mt-0.5 text-[12.5px] text-secondary">
                      Parks and fields, 1.5 m/s limit, 2.0 m obstacle brake
                    </div>
                  </button>
                </div>
              </div>

              {/* Readiness Checklist */}
              <div className="rounded-card border border-border bg-surface p-5 text-[13px]">
                <div className="font-medium text-primary">Autonomous Vision Readiness Checklist</div>
                <p className="mt-1 text-[12.5px] text-secondary">
                  Everything Autonomous Vision needs before it can fly. Green items are ready;
                  amber items need attention first.
                </p>
                <div className="mt-3 grid gap-2 sm:grid-cols-2">
                  {readinessItems.map((item) => (
                    <div
                      key={item.id}
                      className="flex items-start gap-2 py-1"
                    >
                      {item.ok ? (
                        <CheckCircle2 size={15} className="mt-0.5 shrink-0 text-emerald-500" />
                      ) : (
                        <XCircle size={15} className="mt-0.5 shrink-0 text-amber-500" />
                      )}
                      <div className="min-w-0">
                        <div className="text-[12.5px] font-medium text-primary">{item.label}</div>
                        <div className="truncate text-[11.5px] text-muted" title={item.detail}>
                          {item.ok ? item.detail : item.fix_hint || item.detail}
                        </div>
                      </div>
                    </div>
                  ))}
                  <div className="flex items-start gap-2 py-1">
                    <CheckCircle2
                      size={15}
                      className={`mt-0.5 shrink-0 ${rangeActive ? "text-emerald-500" : "text-amber-500"}`}
                    />
                    <div className="min-w-0">
                      <div className="text-[12.5px] font-medium text-primary">Range sensor</div>
                      <div className="text-[11.5px] text-muted">
                        {rangeActive ? "Active (MAVLink rangefinder priority)" : "Depth only (advisory monocular)"}
                      </div>
                    </div>
                  </div>
                  <div className="flex items-start gap-2 py-1">
                    <CheckCircle2
                      size={15}
                      className={`mt-0.5 shrink-0 ${
                        status?.autopilot_preflight?.status === "ok" ? "text-emerald-500" : "text-amber-500"
                      }`}
                    />
                    <div className="min-w-0">
                      <div className="text-[12.5px] font-medium text-primary">Autopilot geofence &amp; GCS failsafe</div>
                      <div className="text-[11.5px] text-muted">
                        {status?.autopilot_preflight?.detail || "Inspectable once SITL or FC connects"}
                      </div>
                    </div>
                  </div>
                </div>
              </div>

              {/* Advanced Autonomous Vision Limits */}
              <div className="rounded-card border border-border bg-surface p-5 text-[13px] text-secondary">
                <div className="font-medium text-primary">Advanced Autonomous Vision Limits</div>
                <p className="mt-1 text-[12.5px]">
                  Hard caps on how often the Visual Spotter may look, and how quickly it may
                  re-check a target mid-flight. The defaults are a good starting point; raise
                  them only if missions are running out of spotter calls.
                </p>
                <div className="mt-3 divide-y divide-border/70 border-y border-border/70">
                  <div className="flex items-center justify-between gap-4 py-3">
                    <div>
                      <div className="text-[13px] font-medium text-primary">Max Spotter Calls / Skill</div>
                      <div className="text-[12px] text-muted">1 to 50 (default 8)</div>
                    </div>
                    <div className="w-32 shrink-0">
                      <Input
                        type="number"
                        min={1}
                        max={50}
                        value={maxSkillCalls}
                        onChange={(e) => setMaxSkillCalls(Number(e.target.value))}
                      />
                    </div>
                  </div>
                  <div className="flex items-center justify-between gap-4 py-3">
                    <div>
                      <div className="text-[13px] font-medium text-primary">Max Spotter Calls / Mission</div>
                      <div className="text-[12px] text-muted">1 to 200 (default 25)</div>
                    </div>
                    <div className="w-32 shrink-0">
                      <Input
                        type="number"
                        min={1}
                        max={200}
                        value={maxMissionCalls}
                        onChange={(e) => setMaxMissionCalls(Number(e.target.value))}
                      />
                    </div>
                  </div>
                  <div className="flex items-center justify-between gap-4 py-3">
                    <div>
                      <div className="text-[13px] font-medium text-primary">Re-anchor Cooldown (s)</div>
                      <div className="text-[12px] text-muted">1 to 60s (default 6s)</div>
                    </div>
                    <div className="w-32 shrink-0">
                      <Input
                        type="number"
                        min={1}
                        max={60}
                        value={reanchorCooldownS}
                        onChange={(e) => setReanchorCooldownS(Number(e.target.value))}
                      />
                    </div>
                  </div>
                  <div className="flex items-center justify-between gap-4 py-3">
                    <div>
                      <div className="text-[13px] font-medium text-primary">Mid-flight Verify (s)</div>
                      <div className="text-[12px] text-muted">0 disables (default 10s)</div>
                    </div>
                    <div className="w-32 shrink-0">
                      <Input
                        type="number"
                        min={0}
                        max={120}
                        value={verifyIntervalS}
                        onChange={(e) => setVerifyIntervalS(Number(e.target.value))}
                      />
                    </div>
                  </div>
                </div>
                <div className="mt-3 flex justify-end">
                  <Button size="sm" variant="primary" loading={savingLimits} onClick={() => void handleSaveLimits()}>
                    <Save size={13} /> Save Limits
                  </Button>
                </div>
              </div>
            </div>
          )}

          {/* Classic Mode Open-Vocab Grounder Sidecar (unified target grounding config) */}
          <div className="mt-4 rounded-card border border-border bg-surface p-5 text-[13px] text-secondary">
            <div className="flex flex-wrap items-center justify-between gap-2 font-medium text-primary">
              <span>Classic Mode Open-Vocab Grounder (`horus-grounder`, Optional)</span>
              <StatusBadge tone={grounder?.running ? "ok" : "neutral"}>
                {grounder?.running
                  ? `Running (PID ${grounder.pid}${grounder.backend ? ` | ${grounder.backend}` : ""})`
                  : "Stopped"}
              </StatusBadge>
            </div>
            <div className="mt-3 flex flex-col gap-4 border-t border-border pt-3">
              <p className="text-[12.5px] text-secondary">
                Optional add-on for Classic Mode only. It lets the pilot find things by free-text
                description (for example, a red car) instead of only the fixed camera labels. It
                runs as a separate service; Autonomous Vision Mode does not use it and relies on
                the Visual Spotter above instead.
              </p>
              {grounderCap && (
                <CapabilityRequirements cap={grounderCap} mode="inline" alwaysExpandWhenIncomplete={false} forceExpanded />
              )}
              <div className="grid gap-4 sm:grid-cols-2">
                <Field label="Detection Backend" hint="Cloud VLM needs no local GPU">
                  <Select value={grounderBackend} onChange={(e) => setGrounderBackend(e.target.value)}>
                    <option value="auto">Auto (Cloud VLM or Local PyTorch)</option>
                    <option value="cloud-vlm">Cloud VLM (Zero Install, uses AI Pilot key)</option>
                    <option value="grounding-dino-tiny">Grounding DINO (Local PyTorch)</option>
                    <option value="owlv2-base-patch16-ensemble">OWLv2 (Local PyTorch)</option>
                  </Select>
                </Field>
                <Field label="Service Endpoint URL" hint="local or remote horus-grounder">
                  <Input
                    value={grounderUrl}
                    onChange={(e) => setGrounderUrl(e.target.value)}
                    placeholder="http://127.0.0.1:8100"
                  />
                </Field>
              </div>
              <div className="rounded-control border border-border bg-surface px-3.5 py-2.5 text-[12px] text-secondary">
                <div className="font-medium text-primary">Offline Grounder Setup</div>
                <div className="mt-1 text-[12.5px]">
                  Only needed for fully offline free-text detection in Classic Mode. Cloud and
                  local-model backends above do not need this install.
                </div>
                <div className="mt-2 flex flex-col gap-1.5">
                  <span>Install optional Torch/Transformers weights only for offline Classic open-vocab:</span>
                  <CopyCommand command='pip install -e ".[grounder]"' label="grounder extra" />
                </div>
              </div>
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap gap-2">
                  <Button
                    size="sm"
                    variant="primary"
                    loading={grounderBusy === "start"}
                    disabled={grounderBusy !== null}
                    onClick={() => void handleGrounderService("start")}
                  >
                    {grounderBusy === "start" ? "Starting..." : "Start Service"}
                  </Button>
                  <Button
                    size="sm"
                    loading={grounderBusy === "stop"}
                    disabled={grounderBusy !== null}
                    onClick={() => void handleGrounderService("stop")}
                  >
                    {grounderBusy === "stop" ? "Stopping..." : "Stop"}
                  </Button>
                </div>
                <Button
                  size="sm"
                  loading={grounderBusy === "save"}
                  disabled={grounderBusy !== null}
                  onClick={() => void handleSaveGrounder()}
                >
                  {grounderBusy !== "save" && <Save size={13} />}
                  {grounderBusy === "save" ? "Saving..." : "Save Grounder Settings"}
                </Button>
              </div>
            </div>
          </div>
      </Section>
    </div>
  );
}
