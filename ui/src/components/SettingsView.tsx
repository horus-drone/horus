import {
  Check,
  Copy,
  Globe,
  KeyRound,
  Monitor,
  Moon,
  PlugZap,
  QrCode,
  Smartphone,
  Sun,
  Wifi,
} from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { horusApi } from "../api";
import { buildQrMatrix } from "../qr";
import type {
  AiModelOption,
  CapabilityItem,
  McpConfigsResponse,
  Molmo3Status,
  PhoneStatus,
  AutonomyStatus,
  SettingsTab,
  StudioSettingsView,
  StudioStatus,
} from "../types";
import { FlightControlEngineSection } from "./FlightControlEngineSection";
import { SystemPromptSection } from "./SystemPromptSection";
import { Button } from "./common/Button";
import { CapabilityRequirements } from "./common/CapabilityRequirements";
import { CopyCommand } from "./common/CopyCommand";
import { ModelCombobox } from "./common/ModelCombobox";
import { Field, Input, PageHeader, Section, Select, StatusBadge } from "./common/Surface";
import { useToast } from "./common/Toast";

type ThemeMode = "system" | "dark" | "light";

function scrollToSettingsSection(id: string) {
  document.getElementById(`settings-${id}`)?.scrollIntoView({ behavior: "smooth", block: "start" });
}

interface Props {
  focusSection?: SettingsTab;
  focusNonce?: number;
  token: string;
  studioStatus: StudioStatus | null;
  autonomyStatus?: AutonomyStatus | null;
  caps: CapabilityItem[];
  theme: ThemeMode;
  onChangeTheme: (theme: ThemeMode) => void;
  onUpdated: () => void;
}

export function SettingsView({
  focusSection,
  focusNonce = 0,
  token,
  studioStatus,
  autonomyStatus = null,
  caps,
  theme,
  onChangeTheme,
  onUpdated,
}: Props) {
  const toast = useToast();

  const [view, setView] = useState<StudioSettingsView | null>(null);

  // General
  const [defaultScene, setDefaultScene] = useState("indoor_sar");
  const [prefer3dView, setPrefer3dView] = useState(false);
  const [generalSaveState, setGeneralSaveState] = useState<"idle" | "saving" | "saved" | "error">("idle");
  const generalSavedTimerRef = useRef<number | null>(null);
  const generalSaveSeqRef = useRef(0);

  // AI & Vision
  const [provider, setProvider] = useState("auto");
  const [model, setModel] = useState("");
  const [liveModels, setLiveModels] = useState<AiModelOption[]>([]);
  const [liveDefaultModel, setLiveDefaultModel] = useState("");
  const [liveModelSource, setLiveModelSource] = useState<"live" | "fallback">("fallback");
  const [liveModelError, setLiveModelError] = useState<string | null>(null);
  const [loadingModels, setLoadingModels] = useState(false);
  const [baseUrl, setBaseUrl] = useState("");
  const draftModelsRef = useRef<Record<string, string>>({});
  const modelReqSeqRef = useRef(0);
  const [effort, setEffort] = useState("");
  const [ompCommand, setOmpCommand] = useState("omp");
  const [ompModel, setOmpModel] = useState("");
  const [ompThinking, setOmpThinking] = useState("");
  const [claudeCommand, setClaudeCommand] = useState("claude");
  const [claudeEffort, setClaudeEffort] = useState("");
  const [aiMaxTokens, setAiMaxTokens] = useState(8000);
  const [aiTimeoutS, setAiTimeoutS] = useState(180);
  const [aiMaxTurns, setAiMaxTurns] = useState(40);
  const [molmo3VisionMode, setMolmo3VisionMode] = useState<"video" | "image">("video");
  const [molmo3VideoFps, setMolmo3VideoFps] = useState(2.0);
  const [molmo3VideoDurationS, setMolmo3VideoDurationS] = useState(6);
  const [molmo3VideoMaxFrames, setMolmo3VideoMaxFrames] = useState(8);
  const [molmo3MaxCrops, setMolmo3MaxCrops] = useState(0);
  const [molmo3VramPolicy, setMolmo3VramPolicy] = useState<"auto" | "coexist" | "offload">("auto");
  const [molmo3Status, setMolmo3Status] = useState<Molmo3Status | null>(null);
  const [molmo3Busy, setMolmo3Busy] = useState<"load" | "unload" | null>(null);
  const [apiKeyInput, setApiKeyInput] = useState("");
  const [testingAi, setTestingAi] = useState(false);
  const [aiSaveState, setAiSaveState] = useState<"idle" | "saving" | "saved" | "error">("idle");
  const aiSaveTimerRef = useRef<number | null>(null);
  const aiSavedTimerRef = useRef<number | null>(null);
  const aiSaveSeqRef = useRef(0);
  const aiDraftRef = useRef({
    provider: "auto",
    model: "",
    baseUrl: "",
    effort: "",
    ompCommand: "omp",
    ompModel: "",
    ompThinking: "",
    claudeCommand: "claude",
    claudeEffort: "",
    aiMaxTokens: 8000,
    aiTimeoutS: 180,
    aiMaxTurns: 40,
    molmo3VisionMode: "video" as "video" | "image",
    molmo3VideoFps: 2.0,
    molmo3VideoDurationS: 6,
    molmo3VideoMaxFrames: 8,
    molmo3MaxCrops: 0,
    molmo3VramPolicy: "auto" as "auto" | "coexist" | "offload",
    apiKey: "",
  });
  const [mcpConfigs, setMcpConfigs] = useState<McpConfigsResponse | null>(null);
  const [includeMcpToken, setIncludeMcpToken] = useState(false);
  const [copiedId, setCopiedId] = useState("");
  const [engineRefreshNonce, setEngineRefreshNonce] = useState(0);

  // Phone App
  const [phoneBusy, setPhoneBusy] = useState<"start" | "stop" | null>(null);
  const [phoneMode, setPhoneMode] = useState<"lan" | "tailscale">("lan");
  const [phone, setPhone] = useState<PhoneStatus | null>(null);
  const [copiedUrl, setCopiedUrl] = useState(false);

  useEffect(() => {
    return () => {
      if (aiSaveTimerRef.current !== null) window.clearTimeout(aiSaveTimerRef.current);
      if (aiSavedTimerRef.current !== null) window.clearTimeout(aiSavedTimerRef.current);
      if (generalSavedTimerRef.current !== null) window.clearTimeout(generalSavedTimerRef.current);
    };
  }, []);

  useEffect(() => {
    if (!focusSection || focusNonce <= 0) return;
    scrollToSettingsSection(focusSection);
  }, [focusSection, focusNonce]);

  useEffect(() => {
    horusApi
      .getStudioSettings(token)
      .then((v) => {
        setView(v);
        const s = v.settings;
        const nextScene = s.default_scene || "indoor_sar";
        const nextPrefer3d = Boolean(s.prefer_3d_view);
        const nextProvider = s.ai_provider;
        const nextModel = s.model;
        const nextBaseUrl = s.base_url;
        const nextEffort = s.reasoning_effort;
        const nextOmpCommand = s.omp_command || "omp";
        const nextOmpModel = s.omp_model || "";
        const nextOmpThinking = s.omp_thinking || "";
        const nextClaudeCommand = s.claude_command || "claude";
        const nextClaudeEffort = s.claude_effort || "";
        const nextMaxTokens = s.ai_max_tokens ?? 8000;
        const nextTimeoutS = s.ai_timeout_s ?? 180;
        const nextMaxTurns = s.ai_max_turns ?? 40;
        const nextM3Vision: "video" | "image" = s.molmo3_vision_mode === "image" ? "image" : "video";
        const nextM3Fps = s.molmo3_video_fps ?? 2.0;
        const nextM3Dur = s.molmo3_video_duration_s ?? 6;
        const nextM3Frames = s.molmo3_video_max_frames ?? 8;
        const nextM3Crops = s.molmo3_max_crops ?? 0;
        const nextM3Policy: "auto" | "coexist" | "offload" =
          s.molmo3_vram_policy === "coexist" || s.molmo3_vram_policy === "offload" ? s.molmo3_vram_policy : "auto";

        setDefaultScene(nextScene);
        setPrefer3dView(nextPrefer3d);
        setProvider(nextProvider);
        setModel(nextModel);
        draftModelsRef.current[nextProvider] = nextModel;
        setBaseUrl(nextBaseUrl);
        setEffort(nextEffort);
        setOmpCommand(nextOmpCommand);
        setOmpModel(nextOmpModel);
        setOmpThinking(nextOmpThinking);
        setClaudeCommand(nextClaudeCommand);
        setClaudeEffort(nextClaudeEffort);
        setAiMaxTokens(nextMaxTokens);
        setAiTimeoutS(nextTimeoutS);
        setAiMaxTurns(nextMaxTurns);
        setMolmo3VisionMode(nextM3Vision);
        setMolmo3VideoFps(nextM3Fps);
        setMolmo3VideoDurationS(nextM3Dur);
        setMolmo3VideoMaxFrames(nextM3Frames);
        setMolmo3MaxCrops(nextM3Crops);
        setMolmo3VramPolicy(nextM3Policy);
        aiDraftRef.current = {
          provider: nextProvider,
          model: nextModel,
          baseUrl: nextBaseUrl,
          effort: nextEffort,
          ompCommand: nextOmpCommand,
          ompModel: nextOmpModel,
          ompThinking: nextOmpThinking,
          claudeCommand: nextClaudeCommand,
          claudeEffort: nextClaudeEffort,
          aiMaxTokens: nextMaxTokens,
          aiTimeoutS: nextTimeoutS,
          aiMaxTurns: nextMaxTurns,
          molmo3VisionMode: nextM3Vision,
          molmo3VideoFps: nextM3Fps,
          molmo3VideoDurationS: nextM3Dur,
          molmo3VideoMaxFrames: nextM3Frames,
          molmo3MaxCrops: nextM3Crops,
          molmo3VramPolicy: nextM3Policy,
          apiKey: "",
        };
      })
      .catch(() => {});

    horusApi
      .getMolmo3Status(token)
      .then(setMolmo3Status)
      .catch(() => {});

    horusApi
      .getPhoneStatus(token)
      .then((p) => {
        setPhone(p);
        if (p.serve_active) setPhoneMode("tailscale");
      })
      .catch(() => {});
  }, [token]);

  useEffect(() => {
    horusApi.getMcpConfigs(token, includeMcpToken).then(setMcpConfigs).catch(() => {});
  }, [token, includeMcpToken, studioStatus?.mcp_url]);

  const fetchProviderModels = useCallback(
    async (targetProvider: string, customUrl?: string, unsavedApiKey?: string) => {
      const reqId = ++modelReqSeqRef.current;
      if (targetProvider === "omp" || targetProvider === "claude-code" || targetProvider === "molmo3") {
        setLiveModels([]);
        setLiveDefaultModel("");
        setLiveModelError(null);
        setLoadingModels(false);
        return;
      }
      setLoadingModels(true);
      try {
        const useUrl =
          targetProvider === "custom" || targetProvider === "openai" || targetProvider === "anthropic";
        const res = await horusApi.getAiModels(
          token,
          targetProvider,
          useUrl ? customUrl?.trim() || undefined : undefined,
          unsavedApiKey?.trim() || undefined,
        );
        if (reqId !== modelReqSeqRef.current) return;
        setLiveModels(res.models || []);
        setLiveDefaultModel(res.default_model || "");
        setLiveModelSource(res.source);
        setLiveModelError(res.error);
      } catch (e: unknown) {
        if (reqId !== modelReqSeqRef.current) return;
        setLiveModels([]);
        setLiveModelSource("fallback");
        setLiveModelError(e instanceof Error ? e.message : String(e));
      } finally {
        if (reqId === modelReqSeqRef.current) {
          setLoadingModels(false);
        }
      }
    },
    [token],
  );

  useEffect(() => {
    const delayMs = apiKeyInput.trim() || baseUrl.trim() ? 350 : 0;
    const timer = window.setTimeout(() => {
      void fetchProviderModels(provider, baseUrl, apiKeyInput);
    }, delayMs);
    return () => window.clearTimeout(timer);
  }, [provider, baseUrl, apiKeyInput, engineRefreshNonce, fetchProviderModels]);

  const secretKeyForProvider = (p: string): string | null => {
    if (p === "openai") return "OPENAI_API_KEY";
    if (p === "anthropic") return "ANTHROPIC_API_KEY";
    if (p === "gemini") return "GEMINI_API_KEY";
    if (p === "openrouter") return "OPENROUTER_API_KEY";
    if (p === "groq") return "GROQ_API_KEY";
    if (p === "custom") return "CUSTOM_API_KEY";
    return null;
  };

  const persistGeneral = useCallback(
    async (
      overrides?: Partial<{ defaultScene: string; prefer3dView: boolean; theme: ThemeMode }>,
    ) => {
      const nextScene = overrides?.defaultScene ?? defaultScene;
      const nextPrefer3d = overrides?.prefer3dView ?? prefer3dView;
      const nextTheme = overrides?.theme ?? theme;
      const seq = ++generalSaveSeqRef.current;
      setGeneralSaveState("saving");
      try {
        const updated = await horusApi.putStudioSettings(token, {
          default_scene: nextScene,
          prefer_3d_view: nextPrefer3d,
          theme: nextTheme === "light" ? "light" : "dark",
        });
        if (seq !== generalSaveSeqRef.current) return;
        setView(updated);
        setGeneralSaveState("saved");
        if (generalSavedTimerRef.current !== null) {
          window.clearTimeout(generalSavedTimerRef.current);
        }
        generalSavedTimerRef.current = window.setTimeout(() => {
          setGeneralSaveState((prev) => (prev === "saved" ? "idle" : prev));
        }, 2000);
        onUpdated();
      } catch (e: unknown) {
        if (seq === generalSaveSeqRef.current) {
          setGeneralSaveState("error");
        }
        toast.error("Failed to save general settings", e instanceof Error ? e.message : String(e));
      }
    },
    [defaultScene, prefer3dView, theme, token, onUpdated, toast],
  );

  const persistAiSettings = useCallback(
    async (overrides?: Partial<typeof aiDraftRef.current>) => {
      if (aiSaveTimerRef.current !== null) {
        window.clearTimeout(aiSaveTimerRef.current);
        aiSaveTimerRef.current = null;
      }
      const next = {
        ...aiDraftRef.current,
        ...overrides,
      };
      aiDraftRef.current = next;
      const seq = ++aiSaveSeqRef.current;
      setAiSaveState("saving");
      try {
        const secrets: Record<string, string> = {};
        const sk = secretKeyForProvider(next.provider);
        const keyTrimmed = next.apiKey.trim();
        if (sk && keyTrimmed) secrets[sk] = keyTrimmed;
        const updated = await horusApi.putStudioSettings(token, {
          ai_provider: next.provider,
          model: next.model,
          base_url:
            next.provider === "custom" || next.provider === "openai" || next.provider === "anthropic"
              ? next.baseUrl
              : "",
          reasoning_effort: next.effort,
          claude_command: next.claudeCommand,
          claude_effort: next.claudeEffort,
          omp_command: next.ompCommand,
          omp_model: next.ompModel,
          omp_thinking: next.ompThinking,
          ai_max_tokens: next.aiMaxTokens,
          ai_timeout_s: next.aiTimeoutS,
          ai_max_turns: next.aiMaxTurns,
          molmo3_vision_mode: next.molmo3VisionMode,
          molmo3_video_fps: next.molmo3VideoFps,
          molmo3_video_duration_s: next.molmo3VideoDurationS,
          molmo3_video_max_frames: next.molmo3VideoMaxFrames,
          molmo3_max_crops: next.molmo3MaxCrops,
          molmo3_vram_policy: next.molmo3VramPolicy,
          ...(Object.keys(secrets).length ? { secrets } : {}),
        });
        if (seq !== aiSaveSeqRef.current) return;
        setView(updated);
        if (keyTrimmed && aiDraftRef.current.apiKey.trim() === keyTrimmed) {
          aiDraftRef.current.apiKey = "";
          setApiKeyInput("");
          setEngineRefreshNonce((n) => n + 1);
        }
        setAiSaveState("saved");
        if (aiSavedTimerRef.current !== null) window.clearTimeout(aiSavedTimerRef.current);
        aiSavedTimerRef.current = window.setTimeout(() => {
          setAiSaveState((prev) => (prev === "saved" ? "idle" : prev));
        }, 2000);
        onUpdated();
      } catch (e: unknown) {
        if (seq === aiSaveSeqRef.current) {
          setAiSaveState("error");
        }
        toast.error("Failed to save AI settings", e instanceof Error ? e.message : String(e));
      }
    },
    [token, onUpdated, toast],
  );

  const scheduleAiSave = (overrides?: Partial<typeof aiDraftRef.current>, delayMs = 550) => {
    if (overrides) {
      aiDraftRef.current = { ...aiDraftRef.current, ...overrides };
    }
    if (aiSaveTimerRef.current !== null) {
      window.clearTimeout(aiSaveTimerRef.current);
    }
    aiSaveTimerRef.current = window.setTimeout(() => {
      aiSaveTimerRef.current = null;
      void persistAiSettings();
    }, delayMs);
  };

  const flushAiSave = async () => {
    if (aiSaveTimerRef.current !== null) {
      window.clearTimeout(aiSaveTimerRef.current);
      aiSaveTimerRef.current = null;
      await persistAiSettings();
    }
  };

  const handleSelectProvider = (nextProvider: string) => {
    draftModelsRef.current[provider] = model;
    const nextModel = draftModelsRef.current[nextProvider] ?? "";
    setProvider(nextProvider);
    setModel(nextModel);
    setApiKeyInput("");
    setLiveModels([]);
    setLiveDefaultModel("");
    setLiveModelError(null);
    aiDraftRef.current = {
      ...aiDraftRef.current,
      provider: nextProvider,
      model: nextModel,
      apiKey: "",
    };
    void persistAiSettings({ provider: nextProvider, model: nextModel, apiKey: "" });
  };

  const handleSelectModel = (nextModel: string) => {
    setModel(nextModel);
    draftModelsRef.current[provider] = nextModel;
    scheduleAiSave({ model: nextModel }, 350);
  };

  const handleTestAi = async () => {
    await flushAiSave();
    setTestingAi(true);
    try {
      const r = await horusApi.testAi(token);
      if (r.ok) toast.success("AI connection verified", `${r.provider}: ${r.detail}`);
      else toast.warning("AI connection test failed", `${r.provider}: ${r.detail}`);
    } catch (e: unknown) {
      const msg = e instanceof Error ? e.message : String(e);
      toast.error("AI connection test failed", msg);
    } finally {
      setTestingAi(false);
    }
  };

  const handlePhoneServe = async (action: "start" | "stop") => {
    setPhoneBusy(action);
    try {
      const next = await horusApi.phoneServe(token, action);
      setPhone(next);
      toast.success(
        action === "start" ? "Tailscale Serve started" : "Tailscale Serve stopped",
        next.tailnet_url || undefined,
      );
    } catch (e: unknown) {
      toast.error(`Tailscale ${action} failed`, e instanceof Error ? e.message : String(e));
    } finally {
      setPhoneBusy(null);
    }
  };

  const copyText = (id: string, value: string) => {
    navigator.clipboard
      ?.writeText(value)
      .then(() => {
        setCopiedId(id);
        toast.info("Copied to clipboard");
        window.setTimeout(() => setCopiedId(""), 1500);
      })
      .catch(() => {});
  };

  const agentsCap = caps.find((c) => c.id === "agents");
  const grounderCap = caps.find((c) => c.id === "grounder");
  const phoneCap = caps.find((c) => c.id === "phone_pwa");

  const secretKey = secretKeyForProvider(provider);
  const phoneUrl = phone?.tailnet_url || phone?.lan_url || phone?.local_url || "";
  const qrRows = phoneUrl ? buildQrMatrix(phoneUrl) : [];
  const hasLiveMcpSession = Boolean(mcpConfigs?.live_session);

  return (
    <div className="mx-auto flex w-full max-w-4xl flex-col gap-10 px-6 py-8">
      <PageHeader
        title="Settings"
        description="Choose the Flight Control Engine, configure your AI Pilot, and connect external MCP agents."
      />

      {/* 1. FLIGHT CONTROL ENGINE (Layer 2 + Unified Target Grounding) */}
      <FlightControlEngineSection
        token={token}
        initialStatus={autonomyStatus}
        refreshNonce={engineRefreshNonce}
        grounderCap={grounderCap}
        onUpdated={() => {
          setEngineRefreshNonce((n) => n + 1);
          onUpdated();
        }}
      />

      {/* 2. AI PILOT (Layer 1) */}
      <div id="settings-ai" className="scroll-mt-20 flex flex-col gap-8">
        <Section
          title="AI Pilot"
          description="The AI that flies the drone when you type in the Mission chat. Pick a provider and add its API key. Keys stay on this computer and are never shown again."
          action={
            <StatusBadge tone={view?.ai_status.configured ? "ok" : "neutral"}>
              {view?.ai_status.configured ? `${view.ai_status.provider} ready` : "Needs setup"}
            </StatusBadge>
          }
        >
          <div className="flex flex-col gap-5 rounded-[10px] border border-border bg-surface p-5">
            {agentsCap && <CapabilityRequirements cap={agentsCap} mode="inline" />}

            <div className="rounded-[8px] border border-border bg-canvas px-3.5 py-3 text-[13px] text-secondary">
              Prefer your own AI agent? You can also navigate to the{" "}
              <button
                type="button"
                onClick={() => scrollToSettingsSection("mcp")}
                className="font-medium text-blue-600 underline-offset-2 hover:underline cursor-pointer dark:text-blue-400"
              >
                Connect External Agents (MCP)
              </button>{" "}
              section below and set up MCP for your agents too, so Claude Code, Codex, Cursor, or any
              MCP-capable harness can fly the drone alongside the built-in pilot.
            </div>

            <div className="grid gap-4 sm:grid-cols-2">
              <Field label="Provider" hint="where the AI runs">
                <Select value={provider} onChange={(e) => handleSelectProvider(e.target.value)}>
                  <option value="auto">Auto-detect (from env or saved keys)</option>
                  <option value="openai">OpenAI</option>
                  <option value="anthropic">Anthropic</option>
                  <option value="gemini">Google Gemini</option>
                  <option value="openrouter">OpenRouter</option>
                  <option value="groq">Groq</option>
                  <option value="custom">Ollama / Custom OpenAI URL</option>
                  <option value="molmo3">Molmo3-4B (Local 4-bit, Vision + Grounding + Video)</option>
                  <option value="omp">OMP / Pi Agent CLI</option>
                  <option value="claude-code">Claude Code CLI</option>
                </Select>
              </Field>

              {provider !== "omp" && provider !== "claude-code" && provider !== "molmo3" && (
                <Field
                  label="Model"
                  hint={
                    liveModelSource === "live"
                      ? `live (${liveModels.length} models)`
                      : liveModelError || "searchable list or custom ID"
                  }
                >
                  <ModelCombobox
                    value={model}
                    defaultModel={liveDefaultModel}
                    options={liveModels}
                    loading={loadingModels}
                    onChange={handleSelectModel}
                    onRefresh={() => void fetchProviderModels(provider, baseUrl, apiKeyInput)}
                    statusHint={
                      liveModelSource === "live"
                        ? `Live ${provider} catalog (${liveModels.length} models)`
                        : liveModelError
                    }
                  />
                </Field>
              )}

              {(provider === "custom" || provider === "openai" || provider === "anthropic") && (
                <Field label="Server URL" hint="only for Ollama, vLLM, or proxies">
                  <Input
                    value={baseUrl}
                    onChange={(e) => {
                      const nextUrl = e.target.value;
                      setBaseUrl(nextUrl);
                      scheduleAiSave({ baseUrl: nextUrl }, 550);
                    }}
                    onBlur={() => void flushAiSave()}
                    placeholder="http://127.0.0.1:11434/v1"
                  />
                </Field>
              )}

              {provider !== "omp" && provider !== "claude-code" && provider !== "molmo3" && (
                <Field label="Thinking Effort" hint="higher = slower but more careful">
                  <Select
                    value={effort}
                    onChange={(e) => {
                      const nextEffort = e.target.value;
                      setEffort(nextEffort);
                      void persistAiSettings({ effort: nextEffort });
                    }}
                  >
                    <option value="">Default</option>
                    <option value="low">Low (faster)</option>
                    <option value="medium">Medium</option>
                    <option value="high">High (deeper planning)</option>
                  </Select>
                </Field>
              )}
            </div>

            {secretKey && (
              <Field
                label={`API Key (${secretKey})`}
                hint={view?.secrets_hints[secretKey] ? `saved ${view.secrets_hints[secretKey]}` : "write-only 0600"}
              >
                <Input
                  type="password"
                  value={apiKeyInput}
                  onChange={(e) => {
                    const nextKey = e.target.value;
                    setApiKeyInput(nextKey);
                    scheduleAiSave({ apiKey: nextKey }, 550);
                  }}
                  onBlur={() => void flushAiSave()}
                  placeholder="Paste API key to save or replace"
                />
              </Field>
            )}

            {provider === "molmo3" && (
              <div className="flex flex-col gap-4 border-t border-border pt-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <span className="text-[14px] font-medium text-primary">
                      Molmo3-4B Local Vision Pilot
                    </span>
                    <StatusBadge tone={molmo3Status?.loaded ? "ok" : molmo3Status?.readiness?.ready ? "neutral" : "warn"}>
                      {molmo3Status?.loaded
                        ? "Loaded"
                        : molmo3Status?.readiness?.ready
                          ? "Ready (Unloaded)"
                          : "Needs Setup"}
                    </StatusBadge>
                  </div>
                  <div className="flex items-center gap-2">
                    <Button
                      size="sm"
                      loading={molmo3Busy === "load"}
                      disabled={!studioStatus || studioStatus.lifecycle !== "running" || Boolean(molmo3Status?.loaded)}
                      onClick={() => {
                        setMolmo3Busy("load");
                        void horusApi
                          .molmo3Lifecycle(token, "load")
                          .then((st) => {
                            setMolmo3Status(st);
                            toast.success("Molmo3 loaded onto accelerator");
                          })
                          .catch((e: unknown) =>
                            toast.error("Molmo3 load failed", e instanceof Error ? e.message : String(e)),
                          )
                          .finally(() => setMolmo3Busy(null));
                      }}
                    >
                      Load
                    </Button>
                    <Button
                      size="sm"
                      loading={molmo3Busy === "unload"}
                      disabled={!studioStatus || studioStatus.lifecycle !== "running" || !molmo3Status?.loaded}
                      onClick={() => {
                        setMolmo3Busy("unload");
                        void horusApi
                          .molmo3Lifecycle(token, "unload")
                          .then((st) => {
                            setMolmo3Status(st);
                            toast.info("Molmo3 unloaded");
                          })
                          .catch((e: unknown) =>
                            toast.error("Molmo3 unload failed", e instanceof Error ? e.message : String(e)),
                          )
                          .finally(() => setMolmo3Busy(null));
                      }}
                    >
                      Unload
                    </Button>
                  </div>
                </div>
                <p className="text-[12.5px] text-secondary">
                  Runs <code className="font-mono text-primary">Imaginare/Molmo3-4B-bnb-4bit</code> locally as your Mission-tab AI Pilot with real-time drone video / camera context and full flight + DAM4SAM locking tool control.
                </p>
                <div className="grid gap-4 sm:grid-cols-3">
                  <Field label="Mission Vision Mode">
                    <Select
                      value={molmo3VisionMode}
                      onChange={(e) => {
                        const v = e.target.value === "image" ? "image" : "video";
                        setMolmo3VisionMode(v);
                        void persistAiSettings({ molmo3VisionMode: v });
                      }}
                    >
                      <option value="video">Live Video Feed (Recommended)</option>
                      <option value="image">Current Frame Only</option>
                    </Select>
                  </Field>
                  <Field label={`Video Sampling FPS (${molmo3VideoFps.toFixed(2)})`} hint="Molmo3 native max: 2.0 fps">
                    <input
                      type="range"
                      min={0.25}
                      max={2.0}
                      step={0.25}
                      value={molmo3VideoFps}
                      onChange={(e) => {
                        const v = Number(e.target.value);
                        setMolmo3VideoFps(v);
                        scheduleAiSave({ molmo3VideoFps: v }, 350);
                      }}
                      className="mt-2 w-full accent-emerald-500 cursor-pointer"
                    />
                  </Field>
                  <Field label="Clip Duration (sec)" hint="trailing video window">
                    <Input
                      type="number"
                      min={1}
                      max={30}
                      value={molmo3VideoDurationS}
                      onChange={(e) => {
                        const v = Math.max(1, Math.min(30, Number(e.target.value) || 6));
                        setMolmo3VideoDurationS(v);
                        scheduleAiSave({ molmo3VideoDurationS: v }, 450);
                      }}
                    />
                  </Field>
                  <Field label="Max Video Frames" hint="2 to 32 frames">
                    <Input
                      type="number"
                      min={2}
                      max={32}
                      value={molmo3VideoMaxFrames}
                      onChange={(e) => {
                        const v = Math.max(2, Math.min(32, Number(e.target.value) || 8));
                        setMolmo3VideoMaxFrames(v);
                        scheduleAiSave({ molmo3VideoMaxFrames: v }, 450);
                      }}
                    />
                  </Field>
                  <Field label="Image Crops" hint="0 = auto by VRAM">
                    <Select
                      value={String(molmo3MaxCrops)}
                      onChange={(e) => {
                        const v = Number(e.target.value);
                        setMolmo3MaxCrops(v);
                        void persistAiSettings({ molmo3MaxCrops: v });
                      }}
                    >
                      <option value="0">Auto (by VRAM)</option>
                      <option value="4">4 crops (6 GB GPU)</option>
                      <option value="8">8 crops (Default)</option>
                      <option value="12">12 crops</option>
                      <option value="24">24 crops (Max)</option>
                    </Select>
                  </Field>
                  <Field label="VRAM Policy">
                    <Select
                      value={molmo3VramPolicy}
                      onChange={(e) => {
                        const v = e.target.value === "coexist" || e.target.value === "offload" ? e.target.value : "auto";
                        setMolmo3VramPolicy(v);
                        void persistAiSettings({ molmo3VramPolicy: v });
                      }}
                    >
                      <option value="auto">Auto</option>
                      <option value="offload">Offload SAM/Depth (&lt;10 GB)</option>
                      <option value="coexist">Coexist in VRAM</option>
                    </Select>
                  </Field>
                </div>
              </div>
            )}

            {provider === "omp" && (
              <div className="flex flex-col gap-4 border-t border-border pt-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-[14px] font-medium text-primary">OMP / Pi CLI Settings</span>
                  <div className="flex gap-2">
                    <Button
                      size="sm"
                      variant={ompCommand === "omp" ? "primary" : "secondary"}
                      onClick={() => {
                        setOmpCommand("omp");
                        void persistAiSettings({ ompCommand: "omp" });
                      }}
                    >
                      Use omp
                    </Button>
                    <Button
                      size="sm"
                      variant={ompCommand === "pi" ? "primary" : "secondary"}
                      onClick={() => {
                        setOmpCommand("pi");
                        void persistAiSettings({ ompCommand: "pi" });
                      }}
                    >
                      Use pi
                    </Button>
                  </div>
                </div>
                <div className="grid gap-4 sm:grid-cols-3">
                  <Field label="Binary Command" hint="executable on PATH">
                    <Input
                      value={ompCommand}
                      onChange={(e) => {
                        const nextCmd = e.target.value;
                        setOmpCommand(nextCmd);
                        scheduleAiSave({ ompCommand: nextCmd }, 550);
                      }}
                      onBlur={() => void flushAiSave()}
                    />
                  </Field>
                  <Field label="Model Pattern" hint="optional override">
                    <Input
                      value={ompModel}
                      onChange={(e) => {
                        const nextOmpModel = e.target.value;
                        setOmpModel(nextOmpModel);
                        scheduleAiSave({ ompModel: nextOmpModel }, 550);
                      }}
                      onBlur={() => void flushAiSave()}
                      placeholder="CLI default"
                    />
                  </Field>
                  <Field label="Thinking Level">
                    <Select
                      value={ompThinking}
                      onChange={(e) => {
                        const nextThinking = e.target.value;
                        setOmpThinking(nextThinking);
                        void persistAiSettings({ ompThinking: nextThinking });
                      }}
                    >
                      <option value="">Default</option>
                      <option value="off">off</option>
                      <option value="minimal">minimal</option>
                      <option value="low">low</option>
                      <option value="medium">medium</option>
                      <option value="high">high</option>
                      <option value="xhigh">xhigh</option>
                      <option value="max">max</option>
                    </Select>
                  </Field>
                </div>
              </div>
            )}

            {provider === "claude-code" && (
              <div className="grid gap-4 border-t border-border pt-4 sm:grid-cols-2">
                <Field label="Claude Binary" hint="executable on PATH">
                  <Input
                    value={claudeCommand}
                    onChange={(e) => {
                      const nextCmd = e.target.value;
                      setClaudeCommand(nextCmd);
                      scheduleAiSave({ claudeCommand: nextCmd }, 550);
                    }}
                    onBlur={() => void flushAiSave()}
                  />
                </Field>
                <Field label="Effort" hint="Claude reasoning level">
                  <Select
                    value={claudeEffort}
                    onChange={(e) => {
                      const nextClaudeEffort = e.target.value;
                      setClaudeEffort(nextClaudeEffort);
                      void persistAiSettings({ claudeEffort: nextClaudeEffort });
                    }}
                  >
                    <option value="">Default</option>
                    <option value="low">low</option>
                    <option value="medium">medium</option>
                    <option value="high">high</option>
                    <option value="max">max</option>
                  </Select>
                </Field>
              </div>
            )}

            <details className="rounded-[8px] border border-border bg-canvas px-3.5 py-2.5 text-[13px] text-secondary">
              <summary className="cursor-pointer select-none font-medium text-primary">
                Advanced limits
              </summary>
              <div className="mt-3 grid gap-4 sm:grid-cols-3">
                <Field label="Max Output Tokens" hint="1000 to 32000">
                  <Input
                    type="number"
                    min={1000}
                    max={32000}
                    value={aiMaxTokens}
                    onChange={(e) => {
                      const nextVal = Number(e.target.value);
                      setAiMaxTokens(nextVal);
                      scheduleAiSave({ aiMaxTokens: nextVal }, 550);
                    }}
                    onBlur={() => void flushAiSave()}
                  />
                </Field>
                <Field label="Turn Timeout (s)" hint="30 to 600s">
                  <Input
                    type="number"
                    min={30}
                    max={600}
                    value={aiTimeoutS}
                    onChange={(e) => {
                      const nextVal = Number(e.target.value);
                      setAiTimeoutS(nextVal);
                      scheduleAiSave({ aiTimeoutS: nextVal }, 550);
                    }}
                    onBlur={() => void flushAiSave()}
                  />
                </Field>
                <Field label="Max Agent Turns" hint="5 to 100 tool loops">
                  <Input
                    type="number"
                    min={5}
                    max={100}
                    value={aiMaxTurns}
                    onChange={(e) => {
                      const nextVal = Number(e.target.value);
                      setAiMaxTurns(nextVal);
                      scheduleAiSave({ aiMaxTurns: nextVal }, 550);
                    }}
                    onBlur={() => void flushAiSave()}
                  />
                </Field>
              </div>
            </details>

            <div className="flex flex-wrap items-center justify-between gap-2 border-t border-border pt-4">
              <span className="text-[12px] text-muted">
                {aiSaveState === "saving"
                  ? "Saving..."
                  : aiSaveState === "saved"
                    ? "Saved"
                    : aiSaveState === "error"
                      ? "Save failed"
                      : ""}
              </span>
              <Button loading={testingAi} onClick={() => void handleTestAi()}>
                {!testingAi && <PlugZap size={14} />} {testingAi ? "Testing…" : "Test Connection"}
              </Button>
            </div>
          </div>
        </Section>

        <SystemPromptSection
          token={token}
          refreshNonce={engineRefreshNonce}
          onSaved={() => {
            setEngineRefreshNonce((n) => n + 1);
            onUpdated();
          }}
        />
      </div>

      {/* 3. CONNECT EXTERNAL AGENTS (MCP) */}
      <div id="settings-mcp" className="scroll-mt-20 flex flex-col gap-6">
        <Section
          title="Connect External Agents (MCP)"
          description={
            mcpConfigs
              ? `Persistent Drone board endpoint: ${mcpConfigs.mcp_url} (${hasLiveMcpSession ? "session running" : "idle · token ready"}). External MCP agents automatically use the active Flight Control Engine selected above.`
              : "Loading MCP configurations…"
          }
          action={
            <label
              className="inline-flex cursor-pointer items-center gap-2 text-[13.5px] text-secondary hover:text-primary"
              title="Embed the persistent bearer token directly into copyable snippets"
            >
              <input
                type="checkbox"
                checked={includeMcpToken}
                onChange={() => setIncludeMcpToken((v) => !v)}
              />
              <KeyRound size={14} />
              <span>Include bearer token</span>
            </label>
          }
        >
          <div className="flex flex-col gap-4">
            {(mcpConfigs?.clients || []).map((c) => (
              <div key={c.id} className="flex flex-col gap-3 rounded-[10px] border border-border bg-surface p-5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h3 className="text-[15px] font-semibold text-primary">{c.name}</h3>
                    <p className="mt-0.5 text-[13px] text-secondary">{c.description}</p>
                  </div>
                  <div className="flex gap-1.5">
                    <Button size="sm" onClick={() => copyText(c.id, c.snippet)}>
                      {copiedId === c.id ? <Check size={13} /> : <Copy size={13} />}
                      {copiedId === c.id ? "Copied" : "Config"}
                    </Button>
                    <Button size="sm" onClick={() => copyText(`${c.id}-cli`, c.cli)}>
                      {copiedId === `${c.id}-cli` ? <Check size={13} /> : <Copy size={13} />}
                      {copiedId === `${c.id}-cli` ? "Copied" : "CLI"}
                    </Button>
                  </div>
                </div>
                <pre className="overflow-x-auto rounded-[8px] border border-border bg-canvas p-3 font-mono text-[12px] leading-relaxed text-primary">
                  {c.snippet}
                </pre>
                <pre className="overflow-x-auto rounded-[8px] border border-border bg-canvas p-3 font-mono text-[12px] text-secondary">
                  {c.cli}
                </pre>
              </div>
            ))}
          </div>
        </Section>

      </div>

      {/* 1. GENERAL & APPEARANCE */}
      <div id="settings-general" className="scroll-mt-20 flex flex-col gap-6">
        <Section
          title="Appearance & Startup"
          description="Choose the theme and what opens first when you launch a world."
          action={
            generalSaveState !== "idle" ? (
              <span className="text-[12px] text-muted">
                {generalSaveState === "saving"
                  ? "Saving..."
                  : generalSaveState === "saved"
                    ? "Saved"
                    : "Save failed"}
              </span>
            ) : undefined
          }
        >
          <div className="flex flex-col gap-5 rounded-[10px] border border-border bg-surface p-5">
            <div className="flex flex-col gap-2">
              <span className="text-[13.5px] font-medium text-primary">Theme</span>
              <div className="flex flex-wrap gap-2.5">
                {(
                  [
                    { id: "dark" as const, label: "Dark", icon: Moon },
                    { id: "light" as const, label: "Light", icon: Sun },
                    { id: "system" as const, label: "Match System", icon: Monitor },
                  ]
                ).map((opt) => {
                  const Icon = opt.icon;
                  return (
                    <Button
                      key={opt.id}
                      size="sm"
                      variant={theme === opt.id ? "primary" : "secondary"}
                      onClick={() => {
                        onChangeTheme(opt.id);
                        void persistGeneral({ theme: opt.id });
                      }}
                    >
                      <Icon size={14} /> {opt.label}
                    </Button>
                  );
                })}
              </div>
            </div>

            <div className="grid gap-4 border-t border-border pt-4 sm:grid-cols-2">
              <Field label="Starting World" hint="the 3D world suggested first">
                <Select
                  value={defaultScene}
                  onChange={(e) => {
                    const nextScene = e.target.value;
                    setDefaultScene(nextScene);
                    void persistGeneral({ defaultScene: nextScene });
                  }}
                >
                  {(studioStatus?.scenes || [
                    { name: "indoor_sar", title: "Indoor SAR Room" },
                    { name: "forest_sar", title: "Forest Search & Rescue" },
                    { name: "urban_plaza", title: "Urban Plaza" },
                    { name: "procedural", title: "Procedural Terrain" },
                  ]).map((sc) => (
                    <option key={sc.name} value={sc.name}>
                      {sc.title} ({sc.name})
                    </option>
                  ))}
                </Select>
              </Field>

              <Field label="Starting View" hint="what you see when a world launches">
                <Select
                  value={prefer3dView ? "3d" : "camera"}
                  onChange={(e) => {
                    const nextPrefer = e.target.value === "3d";
                    setPrefer3dView(nextPrefer);
                    void persistGeneral({ prefer3dView: nextPrefer });
                  }}
                >
                  <option value="camera">Drone Camera Feed</option>
                  <option value="3d">3D Spectator View (with ToF beams)</option>
                </Select>
              </Field>
            </div>
          </div>
        </Section>
      </div>

      {/* 3. PHONE APP */}
      <div id="settings-phone" className="scroll-mt-20 flex flex-col gap-6">
        <Section
          title="Phone App"
          description="Watch live video, see the map, and use emergency HOLD / LAND / HOME from your phone."
          action={
            <StatusBadge tone={phone?.serve_active || phone?.tls_enabled ? "ok" : "neutral"}>
              {phone?.serve_active ? "Tailnet HTTPS" : phone?.tls_enabled ? "LAN HTTPS" : "Local only"}
            </StatusBadge>
          }
        >
          <div className="flex flex-col gap-5">
            {phoneCap && <CapabilityRequirements cap={phoneCap} mode="inline" alwaysExpandWhenIncomplete={false} />}

            <div className="flex flex-col items-start gap-5 rounded-[10px] border border-border bg-surface p-5 sm:flex-row">
              {qrRows.length > 0 ? (
                <svg
                  className="h-36 w-36 shrink-0 rounded-[8px] border border-border bg-white p-2"
                  viewBox={`0 0 ${qrRows.length + 4} ${qrRows.length + 4}`}
                  aria-label="Phone companion QR code"
                >
                  <rect width={qrRows.length + 4} height={qrRows.length + 4} fill="#ffffff" />
                  {qrRows.map((row, r) =>
                    row.map((dark, c) =>
                      dark ? <rect key={`${r}-${c}`} x={c + 2} y={r + 2} width="1" height="1" fill="#09090b" /> : null,
                    ),
                  )}
                </svg>
              ) : (
                <div className="flex h-36 w-36 shrink-0 items-center justify-center rounded-[8px] border border-border bg-raised text-muted">
                  <QrCode size={28} />
                </div>
              )}
              <div className="flex min-w-0 flex-1 flex-col gap-3">
                <div className="text-[13.5px] text-secondary">
                  {phone?.serve_active
                    ? "Active link: encrypted Tailscale HTTPS (works anywhere over cellular/internet)."
                    : phone?.tls_enabled
                      ? `Active link: Local LAN HTTPS (${phone.lan_ip || "0.0.0.0"}), no Tailscale required.`
                      : "Local loopback only right now. Choose Wi-Fi LAN mode or Tailscale below to open on your phone."}
                </div>
                <pre className="overflow-x-auto rounded-[8px] border border-border bg-canvas p-3 font-mono text-[12.5px] text-primary">
                  {phoneUrl || "Start Studio with `horus studio --phone --lan` for a dedicated phone link."}
                </pre>
                <div className="flex flex-wrap gap-2">
                  <Button
                    disabled={!phoneUrl}
                    onClick={() => {
                      navigator.clipboard?.writeText(phoneUrl).then(() => {
                        setCopiedUrl(true);
                        toast.info("Phone URL copied");
                        window.setTimeout(() => setCopiedUrl(false), 1500);
                      });
                    }}
                  >
                    {copiedUrl ? <Check size={14} /> : <Copy size={14} />} {copiedUrl ? "Copied" : "Copy Active URL"}
                  </Button>
                </div>
              </div>
            </div>

            <div className="flex flex-col gap-4 rounded-[10px] border border-border bg-surface p-5">
              <div className="flex flex-wrap gap-2" role="tablist" aria-label="Phone connection mode">
                <Button
                  size="sm"
                  variant={phoneMode === "lan" ? "primary" : "secondary"}
                  onClick={() => setPhoneMode("lan")}
                >
                  <Wifi size={14} /> Local Wi-Fi / Hotspot (No Tailscale)
                </Button>
                <Button
                  size="sm"
                  variant={phoneMode === "tailscale" ? "primary" : "secondary"}
                  onClick={() => setPhoneMode("tailscale")}
                >
                  <Globe size={14} /> Remote Access (Tailscale HTTPS)
                </Button>
              </div>

              {phoneMode === "lan" ? (
                <div className="flex flex-col gap-3 border-t border-border pt-4 text-[13.5px] text-secondary">
                  <p className="text-primary">
                    Best for field hotspots or home Wi-Fi: uses a built-in self-signed HTTPS certificate and works completely offline without Tailscale.
                  </p>
                  <ol className="list-decimal space-y-2 pl-5">
                    <li>Connect your laptop and phone to the same Wi-Fi network or mobile hotspot.</li>
                    <li>
                      Restart HORUS Studio with LAN HTTPS enabled:
                      <div className="mt-1.5">
                        <CopyCommand command="horus studio --phone --lan" label="LAN Phone command" />
                      </div>
                    </li>
                    <li>
                      Scan the QR code above on your phone, accept the one-time browser security prompt for the local self-signed cert, and tap <strong className="text-primary">Add to Home Screen</strong>.
                    </li>
                  </ol>
                  <div className="text-[12.5px] text-muted">
                    Current status:{" "}
                    <strong className="text-primary">
                      {phone?.tls_enabled ? `LAN HTTPS active on ${phone.lan_ip || "0.0.0.0"}` : "Not started with --lan"}
                    </strong>
                  </div>
                </div>
              ) : (
                <div className="flex flex-col gap-3 border-t border-border pt-4 text-[13.5px] text-secondary">
                  <p className="text-primary">
                    Best when your phone is on cellular or a different network: routes strictly over your private Tailscale tailnet with trusted HTTPS certs.
                  </p>
                  <ol className="list-decimal space-y-2 pl-5">
                    <li>Install Tailscale on both your laptop and phone and sign into the same tailnet.</li>
                    <li>
                      Enable <strong className="text-primary">MagicDNS</strong> and <strong className="text-primary">HTTPS Certificates</strong> in your Tailscale admin console.
                    </li>
                    <li>
                      Start Studio with <code className="font-mono text-primary">horus studio --phone</code> and click <strong className="text-primary">Start Tailscale Serve</strong> below.
                    </li>
                  </ol>
                  <div className="text-[12.5px] text-muted">
                    Tailscale CLI:{" "}
                    <strong className="text-primary">{phone?.tailscale_installed ? "installed" : "not installed"}</strong>
                    {" · "}HTTPS certs:{" "}
                    <strong className="text-primary">{phone?.tailscale_certs ? "enabled" : "disabled"}</strong>
                    {phone?.tailscale_dns ? ` · DNS: ${phone.tailscale_dns}` : ""}
                  </div>
                  <div className="flex flex-wrap gap-2">
                    <Button
                      variant="primary"
                      loading={phoneBusy === "start"}
                      disabled={phoneBusy !== null}
                      onClick={() => void handlePhoneServe("start")}
                    >
                      {phoneBusy !== "start" && <Smartphone size={14} />}
                      {phoneBusy === "start" ? "Starting…" : "Start Tailscale Serve"}
                    </Button>
                    <Button
                      loading={phoneBusy === "stop"}
                      disabled={phoneBusy !== null}
                      onClick={() => void handlePhoneServe("stop")}
                    >
                      {phoneBusy === "stop" ? "Stopping…" : "Stop Serve"}
                    </Button>
                  </div>
                </div>
              )}
            </div>
          </div>
        </Section>
      </div>
    </div>
  );
}
