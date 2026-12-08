import { Eye, EyeOff, KeyRound, PlugZap, RefreshCw, Save, Trash2 } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { horusApi } from "../api";
import type {
  AutonomyStatus,
  GroundingKeyStatus,
  GroundingKeyTestResult,
  GroundingProviderName,
  LocalCoordFormat,
  LocalModelsResponse,
  LocalVlmMode,
  Sam2ModelSize,
} from "../types";
import { Button } from "./common/Button";
import { Field, Input, Select, StatusBadge } from "./common/Surface";
import { useToast } from "./common/Toast";

interface Props {
  token: string;
  initialStatus?: AutonomyStatus | null;
  onUpdated: () => void;
}

function keySourceBadge(
  status: GroundingKeyStatus | undefined,
  provider: GroundingProviderName,
): { tone: "ok" | "neutral"; label: string } {
  if (provider === "agent") return { tone: "ok", label: "Direct Agent Vision" };
  if (provider === "molmo3") return { tone: "ok", label: "Molmo3-4B (4-bit)" };
  if (provider === "local") return { tone: "ok", label: "Offline / Local PC" };
  if (!status || !status.configured) return { tone: "neutral", label: "Needs setup" };
  if (status.source === "env") return { tone: "ok", label: "Configured from .env" };
  if (status.source === "ai_pilot" && provider === "gemini") {
    return { tone: "ok", label: "Configured from AI Pilot" };
  }
  return { tone: "ok", label: "Configured" };
}

/**
 * Visual Spotter (target grounding) configuration, shared by the Manual tab's Lock
 * section so the spotter can be reconfigured in flight without leaving the flight deck.
 * The full Flight Control Engine section in Settings keeps the same controls plus
 * readiness/limits; changes here go through the same settings APIs.
 */
export function VisualSpotterConfig({ token, initialStatus = null, onUpdated }: Props) {
  const toast = useToast();
  const [status, setStatus] = useState<AutonomyStatus | null>(() => initialStatus ?? null);
  const [switchingSpotter, setSwitchingSpotter] = useState(false);
  const [switchingSam2, setSwitchingSam2] = useState(false);

  const [keyInput, setKeyInput] = useState("");
  const [showKey, setShowKey] = useState(false);
  const [savingKey, setSavingKey] = useState(false);
  const [clearingKey, setClearingKey] = useState(false);
  const [testingKey, setTestingKey] = useState(false);
  const [testResult, setTestResult] = useState<GroundingKeyTestResult | null>(null);

  const [localInfo, setLocalInfo] = useState<LocalModelsResponse | null>(null);
  const [localMode, setLocalMode] = useState<LocalVlmMode>(() => initialStatus?.local_vlm?.mode || "managed");
  const [localModelDir, setLocalModelDir] = useState(
    () => initialStatus?.local_vlm?.model_dir || "qwen3.5-4b",
  );
  const [localBaseUrl, setLocalBaseUrl] = useState(
    () => initialStatus?.local_vlm?.base_url || "http://127.0.0.1:11434/v1",
  );
  const [localModel, setLocalModel] = useState(() => initialStatus?.local_vlm?.model || "qwen3.5:4b");
  const [localCoordFormat, setLocalCoordFormat] = useState<LocalCoordFormat>(
    () => initialStatus?.local_vlm?.coord_format || "auto",
  );
  const [localApiKeyInput, setLocalApiKeyInput] = useState("");
  const [localSaveState, setLocalSaveState] = useState<"idle" | "saving" | "saved" | "error">("idle");
  const [refreshingModels, setRefreshingModels] = useState(false);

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
        if (res.local_vlm) {
          setLocalMode(res.local_vlm.mode || "managed");
          setLocalModelDir(res.local_vlm.model_dir || "qwen3.5-4b");
          setLocalBaseUrl(res.local_vlm.base_url || "http://127.0.0.1:11434/v1");
          setLocalModel(res.local_vlm.model || "qwen3.5:4b");
          setLocalCoordFormat(res.local_vlm.coord_format || "auto");
        }
      })
      .catch(() => {});
  }, [token]);

  useEffect(() => {
    loadStatus();
    loadLocalModels();
  }, [token, loadStatus, loadLocalModels]);

  const spotter: GroundingProviderName =
    status?.grounding_provider === "gemini"
      ? "gemini"
      : status?.grounding_provider === "local"
        ? "local"
        : status?.grounding_provider === "molmo3"
          ? "molmo3"
          : status?.grounding_provider === "moondream"
            ? "moondream"
            : "agent";
  const activeKeyStatus =
    spotter === "gemini" ? status?.gemini_key : spotter === "moondream" ? status?.moondream_key : undefined;
  const badge = keySourceBadge(activeKeyStatus, spotter);
  const sam2Size: Sam2ModelSize =
    status?.sam2_size === "sam2.1-hiera-tiny" || status?.sam2_size === "sam2.1-hiera-base-plus"
      ? status.sam2_size
      : "sam2.1-hiera-small";
  const discoveredDirs = localInfo?.discovered_local_dirs || [];
  const remoteModels = localInfo?.remote_models || [];

  const handleSelectSpotter = async (nextProvider: GroundingProviderName) => {
    if (nextProvider === spotter || switchingSpotter) return;
    setSwitchingSpotter(true);
    setKeyInput("");
    setShowKey(false);
    setTestResult(null);
    try {
      await horusApi.putStudioSettings(token, { autonomy_grounding_provider: nextProvider });
      loadStatus();
      onUpdated();
      const label =
        nextProvider === "agent"
          ? "AI Agent Vision (Direct Coordinates)"
          : nextProvider === "molmo3"
            ? "Molmo3-4B (Local 4-bit)"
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

  const persistLocalSpotter = async (
    overrides?: Partial<{
      mode: LocalVlmMode;
      modelDir: string;
      baseUrl: string;
      model: string;
      coordFormat: LocalCoordFormat;
      apiKey: string;
    }>,
  ) => {
    const next = {
      mode: overrides?.mode ?? localMode,
      modelDir: overrides?.modelDir ?? localModelDir,
      baseUrl: overrides?.baseUrl ?? localBaseUrl,
      model: overrides?.model ?? localModel,
      coordFormat: overrides?.coordFormat ?? localCoordFormat,
      apiKey: overrides?.apiKey ?? localApiKeyInput,
    };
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
      if (apiKeyTrimmed) setLocalApiKeyInput("");
      setTestResult(null);
      setLocalSaveState("saved");
      window.setTimeout(() => setLocalSaveState((prev) => (prev === "saved" ? "idle" : prev)), 2000);
      loadStatus();
      loadLocalModels();
      onUpdated();
    } catch (e: unknown) {
      setLocalSaveState("error");
      toast.error("Failed to save local spotter settings", e instanceof Error ? e.message : String(e));
    }
  };

  const handleTestKey = async () => {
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

  return (
    <div className="flex flex-col gap-3 border-t border-border pt-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <KeyRound size={15} className="text-secondary" />
          <span className="text-[13px] font-semibold text-primary">Visual Spotter (Target Grounding)</span>
        </div>
        <StatusBadge tone={badge.tone}>{badge.label}</StatusBadge>
      </div>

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
                  : v === "molmo3"
                    ? "molmo3"
                    : v === "moondream"
                      ? "moondream"
                      : "agent",
            );
          }}
        >
          <option value="agent">AI Agent Vision (Recommended, Direct Coordinates)</option>
          <option value="molmo3">Molmo3-4B (Local 4-bit, Point/Seg/3D/Video)</option>
          <option value="moondream">Moondream Cloud (Optional Spotter)</option>
          <option value="gemini">Gemini Robotics-ER 2 (Optional Spotter)</option>
          <option value="local">Local VLM (PC, Optional Spotter)</option>
        </Select>
      </Field>
      <p className="-mt-1 text-[12px] text-secondary">
        {spotter === "agent"
          ? "Your multimodal AI Pilot or external MCP agent inspects clean 0.0..1.0 coordinate frames and locks DAM4SAM (SAM 2.1) + Depth Anything V2 directly via lock_target()."
          : spotter === "molmo3"
            ? "Runs Imaginare/Molmo3-4B-bnb-4bit in-process for 2D pointing, segmentation masks, metric point depth, 3D boxes, and live video QA/tracking."
            : spotter === "moondream"
              ? "Uses Moondream Cloud (moondream3.1-9B-A2B) for 756px tiled /detect, /point fallback, and spatial-ref verify."
              : spotter === "gemini"
                ? "Uses Google gemini-robotics-er-2-preview (v1beta Interactions API) for bounding-box and [y, x] spotting."
                : "Runs fully offline on this PC via built-in llama-server (./models/local_vlm/) or an external server (Ollama / LM Studio)."}
      </p>

      <Field label="SAM 2.1 Tracker Model">
        <Select
          value={sam2Size}
          disabled={switchingSam2}
          onChange={(e) => {
            const v = e.target.value;
            void handleSelectSam2Size(
              v === "sam2.1-hiera-tiny" || v === "sam2.1-hiera-base-plus" ? v : "sam2.1-hiera-small",
            );
          }}
        >
          <option value="sam2.1-hiera-tiny">sam2.1-hiera-tiny (Fastest)</option>
          <option value="sam2.1-hiera-small">sam2.1-hiera-small (Recommended Default)</option>
          <option value="sam2.1-hiera-base-plus">sam2.1-hiera-base-plus (Highest Accuracy)</option>
        </Select>
      </Field>

      {spotter === "agent" ? (
        <p className="text-[12px] text-secondary">
          Direct agent coordinate grounding: a point that does not confirm a SAM mask, or a mask only a
          few pixels wide, returns <code className="font-mono text-primary">no_lock</code> and flies
          nothing.
        </p>
      ) : spotter === "molmo3" ? (
        <div className="flex flex-col gap-2 rounded-[8px] border border-border bg-canvas px-3 py-2.5 text-[12px] text-secondary">
          <span>
            Uses <code className="font-mono text-primary">Imaginare/Molmo3-4B-bnb-4bit</code> locally
            for target spotting, and can also be selected as your AI Pilot in{" "}
            <strong className="text-primary">Settings -&gt; AI &amp; Vision</strong> to fly via the{" "}
            <strong className="text-primary">Mission</strong> tab.
          </span>
          <div>
            <Button size="sm" loading={testingKey} onClick={() => void handleTestKey()}>
              <PlugZap size={13} /> Check Molmo3 Readiness
            </Button>
          </div>
        </div>
      ) : spotter === "local" ? (
        <div className="flex flex-col gap-3">
          <div className="inline-flex rounded-[8px] border border-border bg-surface p-1">
            <button
              type="button"
              onClick={() => {
                setLocalMode("managed");
                void persistLocalSpotter({ mode: "managed" });
              }}
              className={`rounded-[6px] px-3 py-1.5 text-[12.5px] font-medium transition-colors cursor-pointer ${
                localMode === "managed" ? "bg-accent text-on-accent shadow-xs" : "text-secondary hover:text-primary"
              }`}
            >
              Built-in llama.cpp
            </button>
            <button
              type="button"
              onClick={() => {
                setLocalMode("external");
                void persistLocalSpotter({ mode: "external" });
              }}
              className={`rounded-[6px] px-3 py-1.5 text-[12.5px] font-medium transition-colors cursor-pointer ${
                localMode === "external" ? "bg-accent text-on-accent shadow-xs" : "text-secondary hover:text-primary"
              }`}
            >
              External Server
            </button>
          </div>

          {localMode === "managed" ? (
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
          ) : (
            <div className="flex flex-col gap-3">
              <Field label="Server Base URL" hint="OpenAI /v1 endpoint">
                <Input
                  value={localBaseUrl}
                  onChange={(e) => setLocalBaseUrl(e.target.value)}
                  onBlur={(e) => void persistLocalSpotter({ baseUrl: e.target.value })}
                  placeholder="http://127.0.0.1:11434/v1"
                />
              </Field>
              <Field label="Model ID" hint="must support vision image_url">
                <div className="flex items-center gap-2">
                  <Input
                    list="horus-manual-local-remote-models"
                    value={localModel}
                    onChange={(e) => setLocalModel(e.target.value)}
                    onBlur={(e) => void persistLocalSpotter({ model: e.target.value })}
                    placeholder="qwen3.5:4b"
                  />
                  <Button
                    size="sm"
                    loading={refreshingModels}
                    onClick={() => loadLocalModels(localBaseUrl.trim() || undefined)}
                  >
                    <RefreshCw size={13} /> Refresh
                  </Button>
                </div>
                <datalist id="horus-manual-local-remote-models">
                  {remoteModels.map((m) => (
                    <option key={m} value={m} />
                  ))}
                </datalist>
              </Field>
              <Field label="Bearer API Key (Optional)" hint={status?.local_vlm?.api_key_configured ? "saved" : "leave blank for Ollama / llama-server"}>
                <Input
                  type="password"
                  value={localApiKeyInput}
                  onChange={(e) => setLocalApiKeyInput(e.target.value)}
                  onBlur={(e) => void persistLocalSpotter({ apiKey: e.target.value })}
                  placeholder="Optional server token"
                />
              </Field>
            </div>
          )}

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
        <div className="flex flex-col gap-2">
          {activeKeyStatus?.configured && activeKeyStatus.masked_key && (
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-[8px] border border-border bg-canvas px-3 py-2 text-[12.5px]">
              <span className="font-mono text-primary">
                Saved {spotter === "moondream" ? "Moondream" : "Gemini"} key: {activeKeyStatus.masked_key}
              </span>
              <span className="text-muted">Source: {activeKeyStatus.source}</span>
            </div>
          )}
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
          <div className="flex flex-wrap gap-2">
            <Button variant="primary" size="sm" loading={savingKey} disabled={!keyInput.trim()} onClick={() => void handleSaveKey()}>
              <Save size={13} /> Save Key
            </Button>
            <Button size="sm" loading={testingKey} disabled={!keyInput.trim() && !activeKeyStatus?.configured} onClick={() => void handleTestKey()}>
              <PlugZap size={13} /> Test Connection
            </Button>
            {activeKeyStatus?.configured && (
              <Button size="sm" loading={clearingKey} onClick={() => void handleClearKey()}>
                <Trash2 size={13} /> Clear
              </Button>
            )}
          </div>
        </div>
      )}

      {testResult && (
        <div
          className={`rounded-[8px] border px-3.5 py-2.5 text-[12.5px] ${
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
    </div>
  );
}
