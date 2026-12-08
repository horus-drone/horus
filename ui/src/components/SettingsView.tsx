import {
  Bot,
  Check,
  ChevronRight,
  Compass,
  Copy,
  Globe,
  KeyRound,
  type LucideIcon,
  Monitor,
  Moon,
  PlugZap,
  QrCode,
  Search,
  Smartphone,
  Sun,
  Wifi,
  X,
} from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { horusApi } from "../api";
import { buildQrMatrix } from "../qr";
import type {
  AiModelOption,
  CapabilityItem,
  McpConfigsResponse,
  PhoneStatus,
  AutonomyStatus,
  SettingsTab,
  StudioSettingsView,
  StudioStatus,
} from "../types";
import { FlightControlEngineSection } from "./FlightControlEngineSection";
import { SystemPromptSection } from "./SystemPromptSection";
import { Button } from "./common/Button";
import { StatusDot } from "./common/StatusDot";
import { CapabilityRequirements } from "./common/CapabilityRequirements";
import { CopyCommand } from "./common/CopyCommand";
import { ModelCombobox } from "./common/ModelCombobox";
import { Field, Input, PageHeader, Section, Select, StatusBadge } from "./common/Surface";
import { useToast } from "./common/Toast";

type ThemeMode = "system" | "dark" | "light";

/**
 * Settings categories, following the Abogen web UI pattern: a left rail of
 * categories with only the active one shown, plus instant search. Categories
 * are grouped by task (what am I trying to do): General, Flight & Vision,
 * AI Pilot, External Agents (connecting an external MCP agent is its own
 * setup job, separate from configuring the built-in pilot), and Phone App.
 * Category ids reuse SettingsTab so deep links (openSettings("mcp"), ...)
 * land in the right place.
 */
type SettingsCategoryId = SettingsTab;

function categoryForTab(tab: SettingsTab | undefined): SettingsCategoryId {
  return tab ?? "general";
}

function scrollToSettingsId(id: string) {
  document.getElementById(id)?.scrollIntoView({ behavior: "smooth", block: "start" });
}

const SETTINGS_CATEGORIES: Array<{
  id: SettingsCategoryId;
  label: string;
  description: string;
  icon: LucideIcon;
}> = [
  {
    id: "general",
    label: "General",
    description: "Theme and startup defaults: what HORUS Studio looks like and what it opens first when you launch a world.",
    icon: Monitor,
  },
  {
    id: "engine",
    label: "Flight & Vision",
    description: "How the drone is flown underneath the AI: the Flight Control Engine, the Visual Spotter that finds targets, and the optional Classic grounder.",
    icon: Compass,
  },
  {
    id: "ai",
    label: "AI Providers",
    description: "Built-in AI providers: pick the default, configure its model and key, set limits, and edit its system prompt.",
    icon: Bot,
  },
  {
    id: "mcp",
    label: "MCP Setup",
    description: "Connect an external AI agent (Claude Code, Codex, Cursor or any MCP client) so it can fly the drone instead of, or alongside, the built-in pilot.",
    icon: PlugZap,
  },
  {
    id: "phone",
    label: "Phone App",
    description: "Open HORUS Studio on your phone over local Wi-Fi or Tailscale, with a QR code for the link.",
    icon: Smartphone,
  },
];

/** Built-in AI providers shown as selectable rows in AI Providers. */
const AI_PROVIDERS: Array<{ id: string; label: string; description: string }> = [
  { id: "auto", label: "Auto-detect", description: "Chooses a configured provider from saved keys and environment variables." },
  { id: "openai", label: "OpenAI", description: "Cloud models from OpenAI." },
  { id: "anthropic", label: "Anthropic", description: "Cloud models from Anthropic (Claude)." },
  { id: "gemini", label: "Google Gemini", description: "Cloud models from Google AI." },
  { id: "openrouter", label: "OpenRouter", description: "Many cloud models behind one OpenAI-compatible API." },
  { id: "groq", label: "Groq", description: "Fast cloud inference from Groq." },
  { id: "custom", label: "Ollama / Custom OpenAI URL", description: "A local or self-hosted OpenAI-compatible server (Ollama, vLLM, proxies)." },
  { id: "omp", label: "OMP / Pi Agent CLI", description: "Runs the omp or pi coding-agent CLI on this computer; no API key needed." },
  { id: "claude-code", label: "Claude Code CLI", description: "Runs Claude Code on this computer using its own sign-in; no API key needed." },
];

interface ProviderDraft {
  provider: string;
  model: string;
  baseUrl: string;
  effort: string;
  apiKey: string;
  ompCommand: string;
  ompModel: string;
  ompThinking: string;
  claudeCommand: string;
  claudeEffort: string;
}

interface SettingsSearchEntry {
  id: string;
  categoryId: SettingsCategoryId;
  title: string;
  description: string;
  keywords: string;
  scrollToId?: string;
}

/** Jump-to-category search index, like Abogen's custom settings search items. */
const SETTINGS_SEARCH_INDEX: SettingsSearchEntry[] = [
  {
    id: "theme",
    categoryId: "general",
    title: "Theme",
    description: "Dark, light, or match your system colour scheme.",
    keywords: "theme dark light system appearance mode colour scheme",
  },
  {
    id: "starting-world",
    categoryId: "general",
    title: "Starting World and Starting View",
    description: "The 3D world suggested first, and whether a world opens on the camera feed or the 3D view.",
    keywords: "starting world view startup default scene camera 3d spectator",
  },
  {
    id: "flight-engine",
    categoryId: "engine",
    title: "Flight Control Engine",
    description: "Classic Agent Mode or Autonomous Vision Mode, and its readiness checklist.",
    keywords: "flight control engine classic autonomous vision mode dam4sam switch engine",
  },
  {
    id: "visual-spotter",
    categoryId: "engine",
    title: "Visual Spotter (Target Grounding)",
    description: "Grounding provider, SAM 2.1 tracker model, and depth options for Autonomous Vision.",
    keywords: "visual spotter grounding sam tracker depth gemini local moondream agent lock target",
  },
  {
    id: "autonomy-limits",
    categoryId: "engine",
    title: "Autonomous Vision Limits",
    description: "Advanced approach limits and readiness checks for Autonomous Vision Mode.",
    keywords: "autonomous limits readiness advanced approach rangefinder tof proximity",
  },
  {
    id: "grounder",
    categoryId: "engine",
    title: "Classic Open-Vocab Grounder",
    description: "The optional horus-grounder sidecar for free-text detection in Classic mode.",
    keywords: "grounder grounding dino owlv2 open vocab sidecar vocabulary yolo set_vocabulary",
  },
  {
    id: "ai-provider",
    categoryId: "ai",
    title: "AI Provider and Model",
    description: "Pick the provider and model (or your own omp / Claude binary), server URL, and thinking effort.",
    keywords: "provider model openai anthropic gemini openrouter custom ollama omp claude code binary effort base url",
  },
  {
    id: "ai-key",
    categoryId: "ai",
    title: "AI API Key",
    description: "The provider API key. It stays on this computer and is never shown again.",
    keywords: "api key secret token apikey credential password",
  },
  {
    id: "ai-limits",
    categoryId: "ai",
    title: "AI Pilot Limits",
    description: "Max output tokens, turn timeout, and max agent turns per mission.",
    keywords: "limits tokens timeout turns max output agent turns",
  },
  {
    id: "ai-system-prompt",
    categoryId: "ai",
    scrollToId: "settings-prompt",
    title: "AI Pilot System Prompt",
    description: "The custom system instructions for the Classic and Autonomous pilots.",
    keywords: "system prompt custom instructions pilot prompt classic autonomy",
  },
  {
    id: "mcp-snippets",
    categoryId: "mcp",
    title: "Connect External Agents (MCP)",
    description: "Copyable config and CLI snippets for Claude Code, Codex, Cursor, and other MCP agents.",
    keywords: "mcp external agent claude codex cursor snippet config cli connect endpoint drone board",
  },
  {
    id: "mcp-token",
    categoryId: "mcp",
    title: "Bearer Token in Snippets",
    description: "Choose whether copyable MCP snippets embed the persistent bearer token.",
    keywords: "bearer token include embed snippet secret",
  },
  {
    id: "phone-qr",
    categoryId: "phone",
    title: "Phone App Link and QR Code",
    description: "Open HORUS Studio on your phone: active link, QR code, and copyable URL.",
    keywords: "phone qr code url mobile pwa home screen companion",
  },
  {
    id: "phone-lan",
    categoryId: "phone",
    title: "Phone by Local Wi-Fi (LAN)",
    description: "Offline field mode over Wi-Fi or hotspot with a built-in HTTPS certificate.",
    keywords: "lan wifi wi-fi hotspot offline local certificate phone --lan",
  },
  {
    id: "phone-tailscale",
    categoryId: "phone",
    title: "Phone by Tailscale (Remote)",
    description: "Reach your phone app from anywhere over your private Tailscale tailnet.",
    keywords: "tailscale remote serve magicdns https certs cellular phone --phone",
  },
];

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
  const [activeCategory, setActiveCategory] = useState<SettingsCategoryId>(() =>
    categoryForTab(focusSection)
  );
  const [searchQuery, setSearchQuery] = useState("");
  const [providerDialogOpen, setProviderDialogOpen] = useState(false);
  const [dialogProvider, setDialogProvider] = useState<string | null>(null);
  const [providerDraft, setProviderDraft] = useState<ProviderDraft | null>(null);
  const providerDialogRef = useRef<HTMLDialogElement>(null);
  const settingsTopRef = useRef<HTMLDivElement>(null);

  const selectCategory = (next: SettingsCategoryId) => {
    setActiveCategory(next);
    window.requestAnimationFrame(() => {
      settingsTopRef.current?.scrollIntoView({ block: "start" });
    });
  };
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
    selectCategory(categoryForTab(focusSection));
    setSearchQuery("");
    // selectCategory is stable enough for this one-shot deep-link scroll.
    // eslint-disable-next-line react-hooks/exhaustive-deps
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
          apiKey: "",
        };
      })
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
      if (targetProvider === "omp" || targetProvider === "claude-code") {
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
          theme: nextTheme,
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

  const handleConfigureProvider = (nextProvider: string) => {
    setDialogProvider(nextProvider);
    setProviderDraft(
      nextProvider === provider
        ? {
            provider: nextProvider,
            model,
            baseUrl,
            effort,
            apiKey: apiKeyInput,
            ompCommand,
            ompModel,
            ompThinking,
            claudeCommand,
            claudeEffort,
          }
        : {
            provider: nextProvider,
            model: draftModelsRef.current[nextProvider] ?? "",
            baseUrl: "",
            effort: "",
            apiKey: "",
            ompCommand,
            ompModel,
            ompThinking,
            claudeCommand,
            claudeEffort,
          }
    );
    setProviderDialogOpen(true);
    void fetchProviderModels(
      nextProvider,
      nextProvider === provider ? baseUrl : "",
      nextProvider === provider ? apiKeyInput : ""
    );
  };

  const handleProviderDialogDone = () => {
    if (!providerDraft || !dialogProvider) return;
    const draft = providerDraft;
    draftModelsRef.current[dialogProvider] = draft.model;
    setProvider(dialogProvider);
    setModel(draft.model);
    setBaseUrl(draft.baseUrl);
    setEffort(draft.effort);
    setOmpCommand(draft.ompCommand);
    setOmpModel(draft.ompModel);
    setOmpThinking(draft.ompThinking);
    setClaudeCommand(draft.claudeCommand);
    setClaudeEffort(draft.claudeEffort);
    setApiKeyInput("");
    aiDraftRef.current = {
      ...aiDraftRef.current,
      provider: dialogProvider,
      model: draft.model,
      baseUrl: draft.baseUrl,
      effort: draft.effort,
      ompCommand: draft.ompCommand,
      ompModel: draft.ompModel,
      ompThinking: draft.ompThinking,
      claudeCommand: draft.claudeCommand,
      claudeEffort: draft.claudeEffort,
      apiKey: draft.apiKey,
    };
    void persistAiSettings({
      provider: dialogProvider,
      model: draft.model,
      baseUrl: draft.baseUrl,
      effort: draft.effort,
      ompCommand: draft.ompCommand,
      ompModel: draft.ompModel,
      ompThinking: draft.ompThinking,
      claudeCommand: draft.claudeCommand,
      claudeEffort: draft.claudeEffort,
      apiKey: draft.apiKey,
    });
    setProviderDialogOpen(false);
    setProviderDraft(null);
    setDialogProvider(null);
  };

  const handleProviderDialogCancel = () => {
    setProviderDialogOpen(false);
    setProviderDraft(null);
    setDialogProvider(null);
  };

  useEffect(() => {
    const dialog = providerDialogRef.current;
    if (!dialog) return;
    if (providerDialogOpen && !dialog.open) dialog.showModal();
    else if (!providerDialogOpen && dialog.open) dialog.close();
  }, [providerDialogOpen]);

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

  const grounderCap = caps.find((c) => c.id === "grounder");
  const phoneCap = caps.find((c) => c.id === "phone_pwa");

  const secretKey = secretKeyForProvider(provider);
  const phoneUrl = phone?.tailnet_url || phone?.lan_url || phone?.local_url || "";
  const qrRows = phoneUrl ? buildQrMatrix(phoneUrl) : [];
  const hasLiveMcpSession = Boolean(mcpConfigs?.live_session);

  const searchTerms = searchQuery.trim().toLowerCase().split(/\s+/).filter(Boolean);
  const searchResults =
    searchTerms.length === 0
      ? []
      : SETTINGS_SEARCH_INDEX.filter((entry) => {
          const categoryLabel =
            SETTINGS_CATEGORIES.find((c) => c.id === entry.categoryId)?.label ?? "";
          const hay = [entry.title, entry.description, categoryLabel, entry.keywords]
            .join(" ")
            .toLowerCase();
          return searchTerms.every((term) => hay.includes(term));
        });
  const isSearching = searchQuery.trim().length > 0;
  const activeCategoryMeta =
    SETTINGS_CATEGORIES.find((c) => c.id === activeCategory) ?? SETTINGS_CATEGORIES[0];
  const resolvedProvider =
    view?.ai_status?.effective_provider || view?.ai_status?.provider || "";
  const resolvedProviderLabel =
    AI_PROVIDERS.find((p) => p.id === resolvedProvider)?.label ?? "";
  const activeProviderLabel =
    AI_PROVIDERS.find((p) => p.id === provider)?.label ?? provider;
  const dialogProviderLabel =
    AI_PROVIDERS.find((p) => p.id === dialogProvider)?.label ?? dialogProvider ?? "";
  const dialogSecretKey = dialogProvider ? secretKeyForProvider(dialogProvider) : null;
  const resolvedEnvKey = resolvedProvider ? secretKeyForProvider(resolvedProvider) : null;
  const resolvedHasSavedKey = Boolean(
    resolvedEnvKey && view?.secrets_configured?.[resolvedEnvKey]
  );

  return (
    <div ref={settingsTopRef} className="mx-auto flex w-full max-w-6xl scroll-mt-14 flex-col gap-6 px-4 py-8 sm:px-6">
      <PageHeader
        title="Settings"
        description="Theme and startup, flight and vision, AI providers, MCP setup, and the phone app. Pick a category on the left, or search for a setting."
      />

      {/* Instant settings search (Abogen pattern): results jump to their category. */}
      <div className="flex h-11 items-center gap-2.5 rounded-card border border-border bg-canvas px-3.5 transition-colors hover:border-border-strong focus-within:border-accent">
        <Search size={16} className="shrink-0 text-muted" />
        <input
          value={searchQuery}
          onChange={(e) => setSearchQuery(e.target.value)}
          placeholder="Search settings: theme, grounder, API key, MCP, phone..."
          aria-label="Search settings"
          className="min-w-0 flex-1 bg-transparent text-[14px] text-primary placeholder:text-muted focus:outline-none"
        />
        {searchQuery && (
          <button
            type="button"
            onClick={() => setSearchQuery("")}
            aria-label="Clear settings search"
            className="shrink-0 rounded-chip p-1 text-muted hover:text-primary cursor-pointer"
          >
            <X size={16} />
          </button>
        )}
      </div>

      {isSearching ? (
        <div className="flex flex-col gap-4">
          <div className="flex flex-wrap items-end justify-between gap-3 px-0.5">
            <div>
              <h2 className="text-[16px] font-semibold text-primary">
                Results for {`"${searchQuery.trim()}"`}
              </h2>
              <p className="mt-0.5 text-[12px] text-secondary">
                {searchResults.length} matching {searchResults.length === 1 ? "setting" : "settings"}
              </p>
            </div>
            <Button size="sm" variant="ghost" onClick={() => setSearchQuery("")}>
              Clear search
            </Button>
          </div>

          <div className="rounded-card border border-border bg-surface p-5">
            {searchResults.length === 0 ? (
              <div className="py-10 text-center text-[13.5px] text-muted">
                No settings matched {`"${searchQuery.trim()}"`}. Try fewer words, for example just
                {" "}theme, grounder, token, or phone.
              </div>
            ) : (
              <div className="divide-y divide-border">
                {searchResults.map((entry) => {
                  const categoryLabel =
                    SETTINGS_CATEGORIES.find((c) => c.id === entry.categoryId)?.label ?? "";
                  return (
                    <div
                      key={entry.id}
                      className="flex flex-col gap-3 py-3.5 first:pt-0 last:pb-0 sm:flex-row sm:items-center sm:justify-between"
                    >
                      <div className="min-w-0 flex-1 sm:pr-6">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="text-[13.5px] font-medium text-primary">{entry.title}</span>
                          <StatusBadge>{categoryLabel}</StatusBadge>
                        </div>
                        <p className="mt-1 max-w-xl text-[12.5px] leading-relaxed text-secondary">
                          {entry.description}
                        </p>
                      </div>
                      <Button
                        size="sm"
                        variant="secondary"
                        className="shrink-0"
                        onClick={() => {
                          selectCategory(entry.categoryId);
                          setSearchQuery("");
                          if (entry.scrollToId) {
                            const targetId = entry.scrollToId;
                            window.setTimeout(() => scrollToSettingsId(targetId), 80);
                          }
                        }}
                      >
                        Open in {categoryLabel} <ChevronRight size={14} />
                      </Button>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-5 md:grid-cols-12">
          {/* Settings category rail: horizontal chips on mobile, sticky rail on desktop. */}
          <nav aria-label="Settings categories" className="md:col-span-3">
            <div className="flex gap-1 overflow-x-auto pb-1 md:sticky md:top-20 md:flex-col md:overflow-visible md:pb-0">
              {SETTINGS_CATEGORIES.map((category) => {
                const Icon = category.icon;
                const active = activeCategory === category.id;
                return (
                  <button
                    key={category.id}
                    type="button"
                    onClick={() => selectCategory(category.id)}
                    title={category.description}
                    aria-current={active ? "true" : undefined}
                    className={`flex shrink-0 items-center gap-2.5 rounded-card px-3.5 py-2.5 text-left text-[13px] font-medium transition-colors cursor-pointer md:w-full ${
                      active
                        ? "bg-active text-primary"
                        : "text-secondary hover:bg-hover hover:text-primary"
                    }`}
                  >
                    <Icon size={16} className={active ? "shrink-0 text-accent" : "shrink-0 text-muted"} />
                    <span className="whitespace-nowrap">{category.label}</span>
                    {category.id === "ai" && (
                      <StatusDot
                        status={view?.ai_status.configured ? "ok" : "warn"}
                        className="ml-auto shrink-0"
                      />
                    )}
                    {category.id === "phone" && (
                      <StatusDot
                        status={phone?.serve_active || phone?.tls_enabled ? "ok" : "idle"}
                        className="ml-auto shrink-0"
                      />
                    )}
                  </button>
                );
              })}
            </div>
          </nav>

          <div className="min-w-0 md:col-span-9">
            <p className="mb-4 px-0.5 text-[12.5px] text-secondary">
              <span className="font-medium text-primary">{activeCategoryMeta.label}:</span>{" "}
              {activeCategoryMeta.description}
            </p>

      {/* FLIGHT & VISION (Layer 2 + Unified Target Grounding). Panels stay
          mounted but hidden, so in-progress edits survive category switches. */}
      <div className={activeCategory === "engine" ? "flex flex-col gap-6" : "hidden"}>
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
      </div>

      {/* AI PILOT (Layer 1) */}
      <div id="settings-ai" className={`scroll-mt-20 flex-col gap-8 ${activeCategory === "ai" ? "flex" : "hidden"}`}>
        <Section
          title="AI Providers"
          description="Choose the default AI provider and configure it below. The default provider is the AI that flies the drone from the Mission chat. Each provider shows whether it is ready; use Configure to set its model, server URL and API key. Keys stay on this computer, are never shown again, and changes save automatically."
          action={
            <StatusBadge tone={view?.ai_status.configured ? "ok" : "neutral"}>
              {view?.ai_status.configured ? `${view.ai_status.provider} ready` : "Needs setup"}
            </StatusBadge>
          }
        >
          <div className="flex flex-col gap-5 rounded-card border border-border bg-surface p-5">
            <div>
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-[13.5px] font-medium text-primary">Providers</span>
                <span className="text-[12px] text-muted">
                  The default provider flies missions from the Mission chat.
                </span>
              </div>
              <div className="mt-2 divide-y divide-border/70 border-y border-border/70">
                {AI_PROVIDERS.map((p) => {
                  const isDefault = provider === p.id;
                  const envKey = secretKeyForProvider(p.id);
                  const keySaved = Boolean(envKey && view?.secrets_configured?.[envKey]);
                  const isResolvedFromEnv =
                    provider === "auto" && resolvedProvider === p.id && !keySaved && p.id !== "auto";
                  const stateText =
                    p.id === "auto"
                      ? resolvedProviderLabel && resolvedProvider !== "auto"
                        ? resolvedHasSavedKey
                          ? `Currently using ${resolvedProviderLabel} (your saved key)`
                          : `Currently using ${resolvedProviderLabel} (from environment variables, not configured in HORUS)`
                        : "Picks a configured provider for you"
                      : p.id === "omp"
                        ? `Runs the "${ompCommand}" command on this computer`
                        : p.id === "claude-code"
                          ? "Runs Claude Code on this computer"
                          : keySaved
                            ? "API key saved"
                            : isResolvedFromEnv
                              ? "Key detected in environment"
                              : "No API key saved yet";
                  return (
                    <div key={p.id} className="py-3.5">
                      <div className="flex flex-wrap items-center justify-between gap-3">
                        <div className="min-w-0">
                          <div className="flex flex-wrap items-center gap-2">
                            <span className="text-[13.5px] font-medium text-primary">{p.label}</span>
                            {isDefault && (
                              <span className="rounded-full bg-accent px-2 py-0.5 text-[11px] font-medium text-on-accent">
                                Default
                              </span>
                            )}
                            {provider === "auto" && resolvedProvider === p.id && p.id !== "auto" && (
                              <span className="rounded-full border border-accent px-2 py-0.5 text-[11px] font-medium text-accent">
                                {resolvedHasSavedKey ? "In use via Auto" : "From environment"}
                              </span>
                            )}
                          </div>
                          <p className="mt-0.5 text-[12.5px] text-secondary">{p.description}</p>
                          <p
                            className={
                              keySaved
                                ? "mt-0.5 text-[12px] font-medium text-success"
                                : "mt-0.5 text-[12px] text-muted"
                            }
                          >
                            {stateText}
                          </p>
                        </div>
                        <div className="flex shrink-0 items-center gap-2">
                          {!isDefault && (
                            <Button
                              size="sm"
                              variant="secondary"
                              onClick={() => handleSelectProvider(p.id)}
                            >
                              Use as default
                            </Button>
                          )}
                          <Button
                            size="sm"
                            variant="ghost"
                            onClick={() => handleConfigureProvider(p.id)}
                          >
                            Configure
                          </Button>
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>

            {providerDialogOpen && providerDraft && dialogProvider && (
              <dialog
                ref={providerDialogRef}
                onClose={() => setProviderDialogOpen(false)}
                onClick={(e) => {
                  if (e.target === e.currentTarget) setProviderDialogOpen(false);
                }}
                aria-label={`Configure ${dialogProviderLabel}`}
                className="horus-provider-dialog m-auto max-h-[88vh] w-[min(92vw,560px)] overflow-y-auto rounded-panel border border-border bg-surface p-0 text-primary shadow-overlay"
              >
                <div className="flex items-start justify-between gap-3 px-5 pt-5">
                  <div>
                    <h3 className="text-[15px] font-semibold text-primary">{dialogProviderLabel}</h3>
                    <p className="mt-0.5 text-[12.5px] text-secondary">
                      {AI_PROVIDERS.find((p) => p.id === dialogProvider)?.description}
                    </p>
                  </div>
                  {dialogProvider === provider ? (
                    <span className="rounded-full bg-accent px-2 py-0.5 text-[11px] font-medium text-on-accent">
                      Default
                    </span>
                  ) : (
                    <span className="rounded-full border border-border px-2 py-0.5 text-[11px] font-medium text-muted">
                      Not default yet
                    </span>
                  )}
                </div>
                <div className="flex flex-col gap-4 px-5 pb-5 pt-4">
                  <p className="text-[12.5px] leading-relaxed text-secondary">
                    {dialogProvider === "omp"
                      ? `Runs the "${providerDraft.ompCommand}" coding-agent CLI already installed on this computer. No API key is needed; choose the command variant and model pattern below.`
                      : dialogProvider === "claude-code"
                        ? "Runs Claude Code on this computer with its own sign-in. No API key is needed; set the Claude binary and effort below."
                        : dialogProvider === "auto"
                          ? "Auto-detect picks a configured provider from your saved keys and environment variables. You can still pin a model and thinking effort here."
                          : `Paste an API key for ${dialogProviderLabel} and pick its model below. The key is saved only on this computer and is never shown again.`}
                  </p>
            <div className="flex flex-col gap-4">
              {dialogProvider !== "omp" && dialogProvider !== "claude-code" && (
                <Field
                  label="Model"
                  hint={
                    liveModelSource === "live"
                      ? `live (${liveModels.length} models)`
                      : liveModelError || "searchable list or custom ID"
                  }
                >
                  <ModelCombobox
                    value={providerDraft.model}
                    defaultModel={liveDefaultModel}
                    options={liveModels}
                    loading={loadingModels}
                    onChange={(nextModel) => {
                      if (dialogProvider) draftModelsRef.current[dialogProvider] = nextModel;
                      setProviderDraft((prev) => (prev ? { ...prev, model: nextModel } : prev));
                    }}
                    onRefresh={() =>
                      void fetchProviderModels(dialogProvider ?? provider, providerDraft.baseUrl, providerDraft.apiKey)
                    }
                    statusHint={
                      liveModelSource === "live"
                        ? `Live ${provider} catalog (${liveModels.length} models)`
                        : liveModelError
                    }
                  />
                </Field>
              )}

              {(dialogProvider === "custom" || dialogProvider === "openai" || dialogProvider === "anthropic") && (
                <Field label="Server URL" hint="only for Ollama, vLLM, or proxies">
                  <Input
                    value={providerDraft.baseUrl}
                    onChange={(e) =>
                      setProviderDraft((prev) => (prev ? { ...prev, baseUrl: e.target.value } : prev))
                    }
                    placeholder="http://127.0.0.1:11434/v1"
                  />
                </Field>
              )}

              {dialogProvider !== "omp" && dialogProvider !== "claude-code" && (
                <Field label="Thinking Effort" hint="higher = slower but more careful">
                  <Select
                    value={providerDraft.effort}
                    onChange={(e) =>
                      setProviderDraft((prev) => (prev ? { ...prev, effort: e.target.value } : prev))
                    }
                  >
                    <option value="">Default</option>
                    <option value="low">Low (faster)</option>
                    <option value="medium">Medium</option>
                    <option value="high">High (deeper planning)</option>
                  </Select>
                </Field>
              )}
            </div>

            {dialogSecretKey && (
              <Field
                label={`API Key (${dialogSecretKey})`}
                hint={view?.secrets_hints[dialogSecretKey] ? `saved ${view.secrets_hints[dialogSecretKey]}` : "write-only 0600"}
              >
                <Input
                  type="password"
                  value={providerDraft.apiKey}
                  onChange={(e) =>
                    setProviderDraft((prev) => (prev ? { ...prev, apiKey: e.target.value } : prev))
                  }
                  placeholder="Paste API key to save or replace"
                />
              </Field>
            )}

            {dialogProvider === "omp" && (
              <div className="flex flex-col gap-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-[14px] font-medium text-primary">OMP / Pi CLI Settings</span>
                  <div className="flex gap-2">
                    <Button
                      size="sm"
                      variant={providerDraft.ompCommand === "omp" ? "primary" : "secondary"}
                      onClick={() =>
                        setProviderDraft((prev) => (prev ? { ...prev, ompCommand: "omp" } : prev))
                      }
                    >
                      Use omp
                    </Button>
                    <Button
                      size="sm"
                      variant={providerDraft.ompCommand === "pi" ? "primary" : "secondary"}
                      onClick={() =>
                        setProviderDraft((prev) => (prev ? { ...prev, ompCommand: "pi" } : prev))
                      }
                    >
                      Use pi
                    </Button>
                  </div>
                </div>
                <div className="flex flex-col gap-4">
                  <Field label="Binary Command" hint="executable on PATH">
                    <Input
                      value={providerDraft.ompCommand}
                      onChange={(e) =>
                        setProviderDraft((prev) =>
                          prev ? { ...prev, ompCommand: e.target.value } : prev
                        )
                      }
                    />
                  </Field>
                  <Field label="Model Pattern" hint="optional override">
                    <Input
                      value={providerDraft.ompModel}
                      onChange={(e) =>
                        setProviderDraft((prev) =>
                          prev ? { ...prev, ompModel: e.target.value } : prev
                        )
                      }
                      placeholder="CLI default"
                    />
                  </Field>
                  <Field label="Thinking Level">
                    <Select
                      value={providerDraft.ompThinking}
                      onChange={(e) =>
                        setProviderDraft((prev) =>
                          prev ? { ...prev, ompThinking: e.target.value } : prev
                        )
                      }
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

            {dialogProvider === "claude-code" && (
              <div className="flex flex-col gap-4">
                <Field label="Claude Binary" hint="executable on PATH">
                  <Input
                    value={providerDraft.claudeCommand}
                    onChange={(e) =>
                      setProviderDraft((prev) =>
                        prev ? { ...prev, claudeCommand: e.target.value } : prev
                      )
                    }
                  />
                </Field>
                <Field label="Effort" hint="Claude reasoning level">
                  <Select
                    value={providerDraft.claudeEffort}
                    onChange={(e) =>
                      setProviderDraft((prev) =>
                        prev ? { ...prev, claudeEffort: e.target.value } : prev
                      )
                    }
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
                </div>
                <div className="flex items-center justify-between gap-3 border-t border-border px-5 py-3">
                  <span className="text-[12px] text-muted">
                    {dialogProvider === provider
                      ? "Changes save when you click Done."
                      : "Nothing is saved yet. Done makes this the default provider."}
                  </span>
                  <div className="flex items-center gap-2">
                    <Button size="sm" variant="ghost" onClick={handleProviderDialogCancel}>
                      Cancel
                    </Button>
                    <Button size="sm" variant="primary" onClick={handleProviderDialogDone}>
                      Done
                    </Button>
                  </div>
                </div>
              </dialog>
            )}

            <div className="rounded-control border border-border bg-canvas px-3.5 py-3 text-[13px] text-secondary">
              Prefer your own AI agent? Open{" "}
              <button
                type="button"
                onClick={() => selectCategory("mcp")}
                className="font-medium text-accent underline-offset-2 hover:underline cursor-pointer"
              >
                MCP Setup
              </button>{" "}
              to connect Claude Code, Codex, Cursor or any MCP-capable agent so it can fly the
              drone alongside, or instead of, the built-in pilot.
            </div>

            <div className="border-t border-border pt-4 text-[13px] text-secondary">
              <div className="text-[13.5px] font-medium text-primary">Limits</div>
              <p className="mt-1 text-[12.5px]">
                Caps on how much the AI may output and how long one turn may run. Higher values
                allow longer missions, but the pilot also takes longer to reply. The defaults
                suit most flights.
              </p>
              <div className="mt-3 divide-y divide-border/70 border-y border-border/70">
                <div className="flex items-center justify-between gap-4 py-3">
                  <div>
                    <div className="text-[13px] font-medium text-primary">Max Output Tokens</div>
                    <div className="text-[12px] text-muted">1000 to 32000</div>
                  </div>
                  <div className="w-32 shrink-0">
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
                  </div>
                </div>
                <div className="flex items-center justify-between gap-4 py-3">
                  <div>
                    <div className="text-[13px] font-medium text-primary">Turn Timeout (s)</div>
                    <div className="text-[12px] text-muted">30 to 600s</div>
                  </div>
                  <div className="w-32 shrink-0">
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
                  </div>
                </div>
                <div className="flex items-center justify-between gap-4 py-3">
                  <div>
                    <div className="text-[13px] font-medium text-primary">Max Agent Turns</div>
                    <div className="text-[12px] text-muted">5 to 100 tool loops</div>
                  </div>
                  <div className="w-32 shrink-0">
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
                  </div>
                </div>
              </div>
            </div>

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

        <div id="settings-prompt" className="scroll-mt-20">
          <SystemPromptSection
            token={token}
            refreshNonce={engineRefreshNonce}
            onSaved={() => {
              setEngineRefreshNonce((n) => n + 1);
              onUpdated();
            }}
          />
        </div>
      </div>

      {/* CONNECT EXTERNAL AGENTS (MCP) */}
      <div id="settings-mcp" className={`scroll-mt-20 flex-col gap-6 ${activeCategory === "mcp" ? "flex" : "hidden"}`}>
        <Section
          title="MCP Setup"
          description={
            mcpConfigs
              ? `Persistent Drone board endpoint: ${mcpConfigs.mcp_url} (${hasLiveMcpSession ? "session running" : "idle · token ready"}). External MCP agents automatically use the Flight Control Engine selected in Flight & Vision. Pick your agent below and copy its config snippet or CLI command into that agent's own setup.`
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
              <div key={c.id} className="flex flex-col gap-3 rounded-card border border-border bg-surface p-5">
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
                <pre className="overflow-x-auto rounded-control border border-border bg-canvas p-3 font-mono text-[12px] leading-relaxed text-primary">
                  {c.snippet}
                </pre>
                <pre className="overflow-x-auto rounded-control border border-border bg-canvas p-3 font-mono text-[12px] text-secondary">
                  {c.cli}
                </pre>
              </div>
            ))}
          </div>
        </Section>

      </div>

      {/* APPEARANCE & STARTUP */}
      <div id="settings-general" className={`scroll-mt-20 flex-col gap-6 ${activeCategory === "general" ? "flex" : "hidden"}`}>
        <Section
          title="Appearance & Startup"
          description="How HORUS Studio looks and what it opens with. Theme applies instantly. Starting world and starting view only change what you see the next time a world launches."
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
          <div className="flex flex-col gap-5 rounded-card border border-border bg-surface p-5">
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

      {/* PHONE APP */}
      <div id="settings-phone" className={`scroll-mt-20 flex-col gap-6 ${activeCategory === "phone" ? "flex" : "hidden"}`}>
        <Section
          title="Phone App"
          description="Use HORUS Studio from your phone: live video, map, missions and emergency HOLD / LAND / HOME. Scan the QR code with your phone camera, or copy the link below."
          action={
            <StatusBadge tone={phone?.serve_active || phone?.tls_enabled ? "ok" : "neutral"}>
              {phone?.serve_active ? "Tailnet HTTPS" : phone?.tls_enabled ? "LAN HTTPS" : "Local only"}
            </StatusBadge>
          }
        >
          <div className="flex flex-col gap-5">
            <div className="flex flex-col items-start gap-5 rounded-card border border-border bg-surface p-5 sm:flex-row">
              {qrRows.length > 0 ? (
                <svg
                  className="h-36 w-36 shrink-0 rounded-control border border-border bg-white p-2"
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
                <div className="flex h-36 w-36 shrink-0 items-center justify-center rounded-control border border-border bg-raised text-muted">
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
                <pre className="overflow-x-auto rounded-control border border-border bg-canvas p-3 font-mono text-[12.5px] text-primary">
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

            <div className="flex flex-col gap-4 rounded-card border border-border bg-surface p-5">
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

            <div>
              <div className="text-[13.5px] font-medium text-primary">Phone app requirements</div>
              <p className="mt-1 text-[12.5px] text-secondary">
                Checks for the phone link above. The remote (Tailscale) mode needs these ready;
                plain local Wi-Fi works without them.
              </p>
              {phoneCap && <CapabilityRequirements cap={phoneCap} mode="inline" alwaysExpandWhenIncomplete={false} forceExpanded />}
            </div>
          </div>
        </Section>
      </div>
          </div>
        </div>
      )}
    </div>
  );
}
