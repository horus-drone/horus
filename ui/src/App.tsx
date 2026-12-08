import {
  Box,
  Compass,
  FlaskConical,
  Monitor,
  Moon,
  PanelLeft,
  RotateCcw,
  Settings,
  Sliders,
  Square,
  Sun,
} from "lucide-react";
import { type ReactNode, useCallback, useEffect, useRef, useState } from "react";
import { horusApi, initToken, saveToken, subscribeEvents } from "./api";
import { BenchmarksView } from "./components/BenchmarksView";
import { FlightSettingsPanel } from "./components/FlightSettingsPanel";
import { ManualFlightPanel } from "./components/ManualFlightPanel";
import type { EmergencySignal } from "./components/rc/RcController";
import { MissionChatPanel } from "./components/MissionChatPanel";
import { PhoneView } from "./components/PhoneView";
import { PreflightPanel } from "./components/PreflightPanel";
import { AutonomyFlightBar } from "./components/AutonomyFlightBar";
import { BuiltinScenesGrid } from "./components/SceneGrid";
import { SettingsView } from "./components/SettingsView";
import { SystemLogsView } from "./components/SystemLogsView";
import { TacticalMap } from "./components/TacticalMap";
import { VisualStage } from "./components/VisualStage";
import { WorldsView } from "./components/WorldsView";
import { getAltitudeM, getBatteryPct, getGroundRangeM, getHorizontalSpeedMS } from "./telemetry";
import { Button, StopSessionButton } from "./components/common/Button";
import { ConnectionLostScreen, LandingScreen } from "./components/common/ConnectionScreens";
import { CapabilityRequirements } from "./components/common/CapabilityRequirements";
import { StatusBanner } from "./components/common/StatusBanner";
import { StatusDot } from "./components/common/StatusDot";
import { Input } from "./components/common/Surface";
import { useToast } from "./components/common/Toast";
import { BottomTabBar } from "./components/layout/BottomTabBar";
import type {
  CameraFrame,
  CapabilityItem,
  DroneState,
  LiveMap,
  MapSelection,
  NavId,
  PreflightItem,
  AutonomyStatus,
  SettingsTab,
  StudioStatus,
  TimelineEvent,
} from "./types";

type StageTab = "camera" | "depth" | "3d" | "map";
type FlightPanelTab = "mission" | "manual" | "preflight" | "settings";
type ThemeMode = "system" | "dark" | "light";

/** Theme resolution follows the Abogen web UI: a persisted system/light/dark
 * mode, resolved live against the OS colour scheme. */
function getSystemDark(): boolean {
  if (typeof window === "undefined" || !window.matchMedia) return false;
  return window.matchMedia("(prefers-color-scheme: dark)").matches;
}

function normalizeThemeMode(value: unknown): ThemeMode {
  if (value === "light" || value === "dark" || value === "system") return value;
  return "system";
}

/** Avoid re-rendering the checklist when a silent refresh returns identical data. */
function preflightEqual(a: PreflightItem[], b: PreflightItem[]): boolean {
  if (a.length !== b.length) return false;
  return a.every((item, i) => {
    const next = b[i];
    return (
      item.id === next.id &&
      item.label === next.label &&
      item.status === next.status &&
      item.detail === next.detail
    );
  });
}

const NAV_GROUPS: Array<{
  heading: string;
  items: Array<{ id: NavId; label: string; icon: ReactNode }>;
}> = [
  {
    heading: "Flight",
    items: [
      { id: "flight", label: "Flight Deck", icon: <Compass size={16} strokeWidth={1.7} /> },
      { id: "worlds", label: "Simulators & Drones", icon: <Box size={16} strokeWidth={1.7} /> },
    ],
  },
  {
    heading: "Workspace",
    items: [
      { id: "bench", label: "Benchmarks", icon: <FlaskConical size={16} strokeWidth={1.7} /> },
      { id: "settings", label: "Settings", icon: <Sliders size={16} strokeWidth={1.7} /> },
      { id: "system", label: "Status", icon: <Settings size={16} strokeWidth={1.7} /> },
    ],
  },
];

export function App() {
  const [token, setToken] = useState<string>(() => initToken());
  const [tokenDraft, setTokenDraft] = useState("");
  const [sseState, setSseState] = useState<"live" | "reconnecting" | "unauthorized">("reconnecting");
  const [studioStatus, setStudioStatus] = useState<StudioStatus | null>(null);
  const [caps, setCaps] = useState<CapabilityItem[]>([]);
  const [droneState, setDroneState] = useState<DroneState | null>(null);
  const [autonomyStatus, setAutonomyStatus] = useState<AutonomyStatus | null>(null);
  const [frame, setFrame] = useState<CameraFrame | null>(null);
  const [liveMap, setLiveMap] = useState<LiveMap | null>(null);
  const [events, setEvents] = useState<TimelineEvent[]>([]);
  const [missionText, setMissionText] = useState("");
  const [nav, setNav] = useState<NavId>("flight");
  const [settingsTab, setSettingsTab] = useState<SettingsTab>("general");
  const [settingsFocusNonce, setSettingsFocusNonce] = useState(0);
  const [stageTab, setStageTab] = useState<StageTab>("camera");
  const spectatorHeading = useRef<number | null>(null);
  const [spectatorHeadingReady, setSpectatorHeadingReady] = useState(false);
  const onSpectatorHeading = useCallback((heading: number | null) => {
    const wasReady = spectatorHeading.current !== null;
    spectatorHeading.current = heading;
    if (wasReady !== (heading !== null)) setSpectatorHeadingReady(heading !== null);
  }, []);
  const [flightPanelTab, setFlightPanelTab] = useState<FlightPanelTab>("mission");
  const [preflight, setPreflight] = useState<PreflightItem[]>([]);
  const [loadingPreflight, setLoadingPreflight] = useState(false);
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [prefer3dView, setPrefer3dView] = useState(false);
  const [theme, setTheme] = useState<ThemeMode>(() => {
    try {
      return normalizeThemeMode(localStorage.getItem("horus:theme"));
    } catch {
      // ignore storage failure
      return "system";
    }
  });
  const [systemDark, setSystemDark] = useState<boolean>(getSystemDark);
  const [bootstrapping, setBootstrapping] = useState(false);
  const [bootstrapProgress, setBootstrapProgress] = useState("");
  const [pendingEmergency, setPendingEmergency] = useState<"hold" | "land" | "rth" | null>(null);
  // Bumped by every emergency action: the RC controllers stop their pulses on each change.
  const [emergency, setEmergency] = useState<EmergencySignal>({ seq: 0, action: "hold" });
  const [stoppingSession, setStoppingSession] = useState(false);
  const [launchingScene, setLaunchingScene] = useState<string | null>(null);
  const [sendingMission, setSendingMission] = useState(false);
  const [stoppingMission, setStoppingMission] = useState(false);
  const [resettingMission, setResettingMission] = useState(false);
  const [releasingLock, setReleasingLock] = useState(false);
  const [restoringLink, setRestoringLink] = useState(false);
  const [dismissedError, setDismissedError] = useState(false);
  const [hasConnectedOnce, setHasConnectedOnce] = useState(false);
  const [landingDone, setLandingDone] = useState(false);
  const [landingReady, setLandingReady] = useState(false);
  const [landingStartedAt, setLandingStartedAt] = useState(() => Date.now());
  const [connectionLostVisible, setConnectionLostVisible] = useState(false);
  const frameBackoffUntilRef = useRef(0);
  const toast = useToast();

  const isPhone = new URLSearchParams(window.location.search).get("view") === "phone";

  useEffect(() => {
    if (!window.matchMedia) return;
    const mq = window.matchMedia("(prefers-color-scheme: dark)");
    const onChange = () => setSystemDark(mq.matches);
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, []);

  const resolvedTheme: "light" | "dark" =
    theme === "system" ? (systemDark ? "dark" : "light") : theme;

  useEffect(() => {
    try {
      localStorage.setItem("horus:theme", theme);
    } catch {
      // ignore
    }
    document.documentElement.classList.toggle("dark", resolvedTheme === "dark");
  }, [theme, resolvedTheme]);

  const cycleTheme = () => {
    setTheme((prev) => (prev === "dark" ? "light" : prev === "light" ? "system" : "dark"));
  };

  const openSettings = (tab?: SettingsTab) => {
    if (tab) {
      setSettingsTab(tab);
      setSettingsFocusNonce((n) => n + 1);
    }
    setNav("settings");
  };

  const refreshStudio = useCallback(() => {
    if (!token) return;
    horusApi.getStudioStatus(token).then(setStudioStatus).catch(() => {});
    horusApi.getCapabilities(token, false).then((r) => setCaps(r.capabilities)).catch(() => {});
    horusApi
      .getStudioSettings(token)
      .then((v) => setPrefer3dView(Boolean(v.settings.prefer_3d_view)))
      .catch(() => {});
    horusApi.getAutonomyStatus(token).then(setAutonomyStatus).catch(() => {});
  }, [token]);

  const refreshCaps = async (force: boolean): Promise<CapabilityItem[]> => {
    if (!token) return [];
    const r = await horusApi.getCapabilities(token, force);
    setCaps(r.capabilities);
    return r.capabilities;
  };

  const loadPreflight = useCallback(
    async (opts: { notify?: boolean; silent?: boolean } = {}) => {
      if (!token) return;
      const { notify = false, silent = false } = opts;
      if (!silent) setLoadingPreflight(true);
      try {
        const r = await horusApi.getPreflight(token);
        setPreflight((prev) => (preflightEqual(prev, r.items) ? prev : r.items));
        if (notify) toast.success("Status checks refreshed");
      } catch (e: unknown) {
        if (notify) toast.error("Status check failed", e instanceof Error ? e.message : String(e));
      } finally {
        if (!silent) setLoadingPreflight(false);
      }
    },
    [token, toast],
  );

  useEffect(() => {
    if (!token) return;
    refreshStudio();
    const unsub = subscribeEvents(
      token,
      (ev) => {
        setEvents((prev) => [...prev.slice(-240), ev]);
        if (ev.kind === "studio_status") refreshStudio();
        if (ev.kind === "bootstrap_progress") {
          setBootstrapProgress(`Downloading ${String(ev.asset)}: ${String(ev.state)} (${String(ev.bytes_done || 0)} B)`);
        }
      },
      (nextState) => {
        setSseState(nextState);
        if (nextState === "live") {
          setHasConnectedOnce(true);
          refreshStudio();
        } else if (nextState === "reconnecting") {
          setStudioStatus(null);
          setDroneState(null);
          setLiveMap(null);
          setFrame(null);
        }
      },
    );
    return unsub;
  }, [token, refreshStudio]);

  useEffect(() => {
    setDismissedError(false);
  }, [studioStatus?.error]);

  // The landing screen stays until the first live connection has loaded the
  // studio status, with a short fallback so a failed status fetch cannot
  // strand the user on it while the connection itself is live.
  useEffect(() => {
    if (!hasConnectedOnce) return;
    if (studioStatus) {
      setLandingReady(true);
      return;
    }
    const timer = window.setTimeout(() => setLandingReady(true), 1500);
    return () => window.clearTimeout(timer);
  }, [hasConnectedOnce, studioStatus]);

  // Keep the landing screen up for a minimum moment so its staged progress
  // is actually seen, even when the local service connects instantly.
  useEffect(() => {
    if (!landingReady) return;
    const remaining = Math.max(0, landingStartedAt + 2200 - Date.now());
    const timer = window.setTimeout(() => setLandingDone(true), remaining);
    return () => window.clearTimeout(timer);
  }, [landingReady, landingStartedAt]);

  // Show the connection-lost screen only after the link has stayed down
  // briefly, so a momentary SSE blip does not flash the whole UI away.
  useEffect(() => {
    if (!(landingDone && sseState === "reconnecting")) {
      setConnectionLostVisible(false);
      return;
    }
    const timer = window.setTimeout(() => setConnectionLostVisible(true), 2500);
    return () => window.clearTimeout(timer);
  }, [landingDone, sseState]);

  useEffect(() => {
    frameBackoffUntilRef.current = 0;
    if (!token || sseState !== "live" || studioStatus?.lifecycle !== "running") {
      setDroneState(null);
      setLiveMap(null);
      setFrame(null);
      setPreflight([]);
      return;
    }
    void loadPreflight({ silent: true });
    let cancelled = false;
    let timerId = 0;
    const pollFast = async () => {
      try {
        const [st, lm] = await Promise.all([horusApi.getState(token), horusApi.getLiveMap(token)]);
        if (!cancelled) {
          setDroneState(st);
          setLiveMap(lm);
          const autoSt = ((st as Record<string, unknown>)?.autonomy ||
            (st as Record<string, unknown>)?.robotics) as AutonomyStatus | undefined;
          if (autoSt && autoSt.control_system === "autonomy") {
            setAutonomyStatus((prev) => ({ ...(prev || {}), ...autoSt }));
          }
        }
      } catch {
        // transient disconnect while running
      }
      if (isPhone && Date.now() >= frameBackoffUntilRef.current) {
        try {
          const nextFrame = await horusApi.getFrame(token);
          if (!cancelled) setFrame(nextFrame);
        } catch {
          // Back off briefly if perception camera is still warming up or disabled.
          frameBackoffUntilRef.current = Date.now() + 4000;
        }
      }
      if (!cancelled) {
        timerId = window.setTimeout(() => void pollFast(), 250);
      }
    };
    void pollFast();
    return () => {
      cancelled = true;
      window.clearTimeout(timerId);
    };
  }, [token, sseState, studioStatus?.lifecycle, isPhone, loadPreflight]);

  // Keep the Pre-Flight checklist live while the Flight Deck page is open, on
  // whichever sub-tab: the Status tab's dot must clear on its own when checks
  // start passing (for example after warm-up), without the operator entering
  // the tab. Polling is cheap (the endpoint only reads the in-memory display
  // snapshot) and pauses when the browser tab is hidden.
  useEffect(() => {
    if (nav !== "flight") return;
    if (!token || sseState !== "live" || studioStatus?.lifecycle !== "running") return;
    const tick = () => {
      if (document.visibilityState === "visible") void loadPreflight({ silent: true });
    };
    void loadPreflight({ silent: true });
    const timerId = window.setInterval(tick, 2000);
    document.addEventListener("visibilitychange", tick);
    return () => {
      window.clearInterval(timerId);
      document.removeEventListener("visibilitychange", tick);
    };
  }, [nav, token, sseState, studioStatus?.lifecycle, loadPreflight]);

  const acceptToken = (value: string) => {
    const next = value.trim();
    if (!next) return;
    saveToken(next);
    setToken(next);
    setSseState("reconnecting");
    setHasConnectedOnce(false);
    setLandingDone(false);
    setLandingReady(false);
    setLandingStartedAt(Date.now());
    setStudioStatus(null);
  };

  if (!token || sseState === "unauthorized") {
    return (
      <div className="flex min-h-screen items-center justify-center bg-canvas p-6 text-primary">
        <div className="w-full max-w-md rounded-card border border-border bg-surface p-7">
          <h1 className="text-[20px] font-semibold tracking-tight text-primary">HORUS Studio</h1>
          <p className="mt-1.5 text-[14px] text-secondary">Enter the bearer token printed by `horus` in your terminal.</p>
          <div className="mt-5 flex gap-2.5">
            <Input
              type="password"
              value={tokenDraft}
              onChange={(e) => setTokenDraft(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") acceptToken(tokenDraft);
              }}
              placeholder="Paste bearer token"
            />
            <Button variant="primary" onClick={() => acceptToken(tokenDraft)}>
              Connect
            </Button>
          </div>
        </div>
      </div>
    );
  }

  const sendEmergency = async (action: "hold" | "land" | "rth") => {
    setEmergency((p) => ({ seq: p.seq + 1, action }));
    const label = action === "rth" ? "HOME" : action.toUpperCase();
    setPendingEmergency(action);
    try {
      await horusApi.sendEmergency(token, action);
      toast.warning(`Emergency ${label} sent`, "AI flight tools are locked until your next mission or manual release.");
    } catch (e: unknown) {
      const msg = e instanceof Error ? e.message : String(e);
      toast.error(`Emergency ${label} failed`, msg);
    } finally {
      setPendingEmergency(null);
    }
  };

  const sendMission = async (text: string) => {
    if (!studioStatus?.ai_status.configured) {
      openSettings("ai");
      toast.warning(
        "AI provider not configured",
        "Choose an AI provider in Settings -> AI & Vision, or use the Manual tab in Flight Deck.",
      );
      return;
    }
    setSendingMission(true);
    try {
      await horusApi.sendTask(token, text);
      setMissionText("");
      toast.success("Mission sent", text.length > 72 ? `${text.slice(0, 72)}…` : text);
    } catch (e: unknown) {
      const msg = e instanceof Error ? e.message : String(e);
      toast.error("Mission failed", msg);
    } finally {
      setSendingMission(false);
    }
  };

  const handleStopMission = async () => {
    setStoppingMission(true);
    try {
      await horusApi.stopMission(token);
      toast.info("AI stopped", "Interrupted AI turn and holding drone in place.");
    } catch (e: unknown) {
      const msg = e instanceof Error ? e.message : String(e);
      toast.error("Failed to stop AI", msg);
    } finally {
      setStoppingMission(false);
    }
  };

  const handleResetMission = async () => {
    setResettingMission(true);
    try {
      await horusApi.resetMission(token);
      toast.info("Mission reset", "Started a fresh mission thread.");
    } catch (e: unknown) {
      const msg = e instanceof Error ? e.message : String(e);
      toast.error("Mission reset failed", msg);
    } finally {
      setResettingMission(false);
    }
  };

  const manualMove = async (
    action: string,
    params: Record<string, unknown>,
    opts?: { quiet?: boolean },
  ): Promise<boolean> => {
    if (studioStatus?.lifecycle !== "running") {
      toast.warning("No active session", "Start a session before sending flight or gimbal commands.");
      return false;
    }
    try {
      const { result } = await horusApi.manualMove(token, action, params);
      if (action === "operator_release") {
        toast.info("Operator lock released", "AI flight tools are unlocked without moving the drone.");
      } else if (opts?.quiet) {
        // RC pulses: no success toast (error toasts below stay).
      } else if (result && typeof result === "object" && "task_id" in result && typeof result.task_id === "string") {
        toast.info(`Command queued: ${action}`, `Task ${result.task_id}`);
      } else {
        toast.info(`Command sent: ${action}`);
      }
      return true;
    } catch (e: unknown) {
      const msg = e instanceof Error ? e.message : String(e);
      toast.error(`Command "${action}" failed`, msg);
      return false;
    }
  };

  const handleBootstrap = async () => {
    setBootstrapping(true);
    setBootstrapProgress("Downloading SITL binary & ONNX models…");
    toast.info("Downloading assets", "Fetching ArduCopter SITL and perception models…");
    try {
      const res = await horusApi.bootstrapAssets(token);
      refreshStudio();
      if (res.ready) {
        toast.success("SITL & models ready", "Required standalone assets are verified.");
      } else {
        toast.warning("Download finished with warnings", "Check Status for missing assets.");
      }
    } catch (e: unknown) {
      const msg = e instanceof Error ? e.message : String(e);
      toast.error("Asset download failed", msg);
    } finally {
      setBootstrapping(false);
      setBootstrapProgress("");
    }
  };

  const handleStartSession = async (payload: Record<string, unknown>) => {
    const label = String(payload.scene || payload.mode || "session");
    setDismissedError(false);
    setLaunchingScene(label);
    try {
      const next = await horusApi.startSession(token, payload);
      setStudioStatus(next);
      setStageTab(prefer3dView && next.spectator_url ? "3d" : "camera");
      setNav("flight");
      toast.success("Session started", next.target_label || label);
    } catch (e: unknown) {
      const msg = e instanceof Error ? e.message : String(e);
      toast.error(`Failed to start ${label}`, msg);
      refreshStudio();
    } finally {
      setLaunchingScene(null);
    }
  };

  const handleStopSession = async () => {
    setStoppingSession(true);
    try {
      setStudioStatus(await horusApi.stopSession(token));
      toast.info("Session stopped");
    } catch (e: unknown) {
      const msg = e instanceof Error ? e.message : String(e);
      toast.error("Failed to stop session", msg);
    } finally {
      setStoppingSession(false);
    }
  };

  const handleRestoreLink = async () => {
    setRestoringLink(true);
    try {
      await horusApi.setLinkShaper(token, { delay_ms: 0, jitter_ms: 0, link_cut: false });
      refreshStudio();
      toast.info("AI link restored (0 ms)");
    } catch (e: unknown) {
      toast.error("Failed to restore AI link", e instanceof Error ? e.message : String(e));
    } finally {
      setRestoringLink(false);
    }
  };

  const running = sseState === "live" && studioStatus?.lifecycle === "running";

  const handleUseDifferentToken = () => {
    saveToken("");
    setToken("");
    setTokenDraft("");
    setSseState("reconnecting");
    setHasConnectedOnce(false);
    setLandingDone(false);
    setLandingReady(false);
    setLandingStartedAt(Date.now());
    setStudioStatus(null);
  };

  // Startup landing screen until the first live connection finishes loading,
  // then a full connection-lost screen if that connection drops. The token
  // screen (above) still takes precedence when there is no usable token.
  const landingPhase = sseState === "live" ? (studioStatus ? 2 : 1) : 0;
  if (!landingDone) {
    return <LandingScreen phase={landingPhase} onUseDifferentToken={handleUseDifferentToken} />;
  }
  if (connectionLostVisible) {
    return <ConnectionLostScreen onUseDifferentToken={handleUseDifferentToken} />;
  }

  if (isPhone) {
    return (
      <PhoneView
        running={running}
        onManualMove={manualMove}
        emergency={emergency}
        token={token}
        droneState={droneState}
        liveMap={liveMap}
        frame={frame}
        events={events}
        onEmergency={sendEmergency}
        onSendMission={sendMission}
        onFlyTo={(n, e) => void manualMove("goto", { pose: { north_m: n, east_m: e, up_m: 2.0 } })}
      />
    );
  }

  const veh = droneState?.vehicle;
  const altM = getAltitudeM(veh);
  const gndM = getGroundRangeM(veh);
  const spdMS = getHorizontalSpeedMS(veh);
  const batPct = getBatteryPct(veh);
  const activeScene = studioStatus?.scenes.find((s) => s.name === studioStatus?.scene);
  const hasActiveSession =
    sseState === "live" &&
    (studioStatus?.lifecycle === "running" ||
      studioStatus?.lifecycle === "starting" ||
      studioStatus?.lifecycle === "stopping");
  const lockDesktopViewport = nav === "flight" && hasActiveSession;
  const coreCaps = caps.filter((c) => c.tier !== "optional");
  const readyCoreCapsCount = coreCaps.filter((c) => c.ready).length;
  const builtinCap = caps.find((c) => c.id === "builtin_3d");
  const ThemeIcon = theme === "light" ? Sun : theme === "dark" ? Moon : Monitor;

  const linkDelayMs = studioStatus?.link_shaper.delay_ms ?? 0;
  const linkCut = Boolean(studioStatus?.link_shaper.link_cut);
  const showOperatorLockBanner = Boolean(running && droneState?.operator_lock);
  const showLinkShaperBanner = Boolean(running && (linkCut || linkDelayMs > 0));
  const showBootstrapBanner = Boolean(bootstrapping && bootstrapProgress);
  const persistentError = !dismissedError ? studioStatus?.error || "" : "";
  const errorNewlineIdx = persistentError.indexOf("\n");
  const errorTitle = errorNewlineIdx === -1 ? persistentError : persistentError.slice(0, errorNewlineIdx);
  const errorDetail = errorNewlineIdx === -1 ? undefined : persistentError.slice(errorNewlineIdx + 1).trim();

  const preflightWorstStatus: "ok" | "warn" | "danger" | "idle" =
    preflight.some((i) => i.status === "fail")
      ? "danger"
      : preflight.some((i) => i.status === "warn")
        ? "warn"
        : preflight.length > 0
          ? "ok"
          : "idle";

  const statusDotKind =
    sseState !== "live"
      ? "warn"
      : studioStatus?.lifecycle === "running"
        ? "ok"
        : studioStatus?.lifecycle === "error"
          ? "danger"
          : studioStatus?.lifecycle === "starting" || studioStatus?.lifecycle === "bootstrapping"
            ? "warn"
            : "idle";

  return (
    <div
      className={
        lockDesktopViewport
          ? "flex min-h-screen bg-canvas text-primary lg:h-screen lg:overflow-hidden"
          : "flex min-h-screen bg-canvas text-primary"
      }
    >
      {/* Grouped Left Sidebar */}
      <aside
        aria-label="HORUS Studio navigation"
        className={`sticky top-0 hidden h-screen shrink-0 flex-col border-r border-border bg-sidebar transition-[width] duration-150 md:flex ${
          sidebarCollapsed ? "w-[64px]" : "w-[248px]"
        }`}
      >
        <div
          className={`flex h-14 shrink-0 items-center border-b border-border ${
            sidebarCollapsed ? "justify-center px-2" : "justify-between px-4"
          }`}
        >
          {!sidebarCollapsed && (
            <button
              type="button"
              onClick={() => setNav("flight")}
              className="flex items-center gap-2.5 text-left cursor-pointer"
            >
              <img src="/icon.svg" alt="" className="h-7 w-7 shrink-0 rounded-chip" />
              <span className="flex items-baseline gap-1.5">
                <span className="text-[15.5px] font-semibold tracking-tight text-primary">HORUS</span>
                <span className="text-[12.5px] text-muted">Studio</span>
              </span>
            </button>
          )}
          <button
            type="button"
            onClick={() => setSidebarCollapsed((c) => !c)}
            aria-label={sidebarCollapsed ? "Expand sidebar" : "Collapse sidebar"}
            className="inline-flex h-8 w-8 items-center justify-center rounded-chip text-secondary hover:bg-hover hover:text-primary cursor-pointer"
          >
            <PanelLeft size={16} strokeWidth={1.7} />
          </button>
        </div>

        <nav className="flex flex-1 flex-col gap-5 overflow-y-auto p-3">
          {NAV_GROUPS.map((group) => (
            <div key={group.heading} className="flex flex-col gap-1">
              {!sidebarCollapsed && (
                <div className="px-3 pb-1 text-[11.5px] font-medium uppercase tracking-wider text-muted">
                  {group.heading}
                </div>
              )}
              {group.items.map((item) => {
                const active = nav === item.id;
                const badgeNode =
                  !sidebarCollapsed && item.id === "flight" && (active || hasActiveSession) ? (
                    <StatusDot status={statusDotKind === "idle" ? "warn" : statusDotKind} />
                  ) : !sidebarCollapsed && item.id === "worlds" && running ? (
                    <StatusDot status="ok" />
                  ) : !sidebarCollapsed && item.id === "settings" ? (
                    <StatusDot status={studioStatus?.ai_status.configured ? "ok" : "warn"} />
                  ) : !sidebarCollapsed && item.id === "system" && coreCaps.length > 0 ? (
                    <span className="ml-auto font-mono text-[11.5px] text-muted tabular-nums">
                      {readyCoreCapsCount}/{coreCaps.length}
                    </span>
                  ) : null;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => setNav(item.id)}
                    title={sidebarCollapsed ? item.label : undefined}
                    className={`flex items-center justify-between gap-2.5 rounded-control px-3 py-2 text-[14px] font-medium transition-colors cursor-pointer ${
                      sidebarCollapsed ? "justify-center px-0" : ""
                    } ${active ? "bg-active text-primary" : "text-secondary hover:bg-hover hover:text-primary"}`}
                  >
                    <span className="flex min-w-0 items-center gap-3">
                      {item.icon}
                      {!sidebarCollapsed && <span className="truncate">{item.label}</span>}
                    </span>
                    {badgeNode}
                  </button>
                );
              })}
            </div>
          ))}
        </nav>

        <div className="flex flex-col gap-3 border-t border-border p-3.5">
          {!sidebarCollapsed && (
            <div className="flex items-center justify-between gap-2">
              <button
                type="button"
                onClick={() => setNav("worlds")}
                className="min-w-0 text-left hover:underline cursor-pointer"
              >
                <StatusDot
                  status={statusDotKind}
                  label={
                    sseState !== "live"
                      ? "Disconnected"
                      : studioStatus?.target_label || "Connected"
                  }
                />
              </button>
              {running && (
                <button
                  type="button"
                  title="Stop active session"
                  aria-label="Stop active session"
                  onClick={() => void handleStopSession()}
                  className="inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-chip text-secondary hover:bg-hover hover:text-danger cursor-pointer"
                >
                  <Square size={12} />
                </button>
              )}
            </div>
          )}

          <div className={`flex items-center ${sidebarCollapsed ? "justify-center" : "justify-between"}`}>
            {!sidebarCollapsed && (
              <button type="button" onClick={() => openSettings("ai")} className="hover:underline cursor-pointer">
                <StatusDot
                  status={studioStatus?.ai_status.configured ? "ok" : "warn"}
                  label={studioStatus?.ai_status.configured ? `AI: ${studioStatus.ai_status.provider}` : "AI not configured"}
                />
              </button>
            )}
            <button
              type="button"
              onClick={cycleTheme}
              title={`Theme: ${theme}`}
              aria-label={`Switch theme (current: ${theme})`}
              className="inline-flex h-8 w-8 items-center justify-center rounded-chip text-secondary hover:bg-hover hover:text-primary cursor-pointer"
            >
              <ThemeIcon size={15} />
            </button>
          </div>
        </div>
      </aside>

      {/* Main Column */}
      <div
        className={
          lockDesktopViewport
            ? "flex min-w-0 flex-1 flex-col lg:min-h-0 lg:overflow-hidden"
            : "flex min-w-0 flex-1 flex-col"
        }
      >
        <header className="sticky top-0 z-30 flex h-14 shrink-0 items-center justify-between gap-3 border-b border-border bg-canvas px-3 md:px-5">
          <div className="flex min-w-0 items-center gap-4">
            <span className="text-[15.5px] font-semibold tracking-tight md:hidden">HORUS</span>
            <dl
              aria-label="Live telemetry"
              className="hidden flex-wrap items-center gap-x-5 gap-y-1 font-mono text-[13px] text-secondary tabular-nums md:flex"
            >
              <div className="flex items-center gap-1.5">
                <dt className="text-muted">ALT</dt>
                <dd className="font-semibold text-primary">
                  {altM !== null ? `${altM.toFixed(2)}m` : "--"}
                </dd>
              </div>
              <div className="flex items-center gap-1.5">
                <dt className="text-muted">GND</dt>
                <dd className="font-semibold text-primary">
                  {gndM !== null ? `${gndM.toFixed(2)}m` : "--"}
                </dd>
              </div>
              <div className="flex items-center gap-1.5">
                <dt className="text-muted">SPD</dt>
                <dd className="font-semibold text-primary">
                  {spdMS !== null ? `${spdMS.toFixed(1)}m/s` : "--"}
                </dd>
              </div>
              <div className="flex items-center gap-1.5">
                <dt className="text-muted">MODE</dt>
                <dd className="font-semibold text-primary">{veh?.mode || "--"}</dd>
              </div>
              <div className="flex items-center gap-1.5">
                <dt className="text-muted">BAT</dt>
                <dd className="font-semibold text-primary">
                  {batPct !== null ? `${batPct.toFixed(0)}%` : "--"}
                </dd>
              </div>
            </dl>
          </div>

          <div className="flex shrink-0 items-center gap-1.5 md:gap-2" role="group" aria-label="Emergency controls">
            <Button
              size="sm"
              variant="primary"
              disabled={!running}
              title={running ? "Take off to 2 m" : "Start a session to enable takeoff"}
              onClick={() => void manualMove("take_off", { altitude_m: 2.0, ttl_s: 90 })}
            >
              Take Off
            </Button>
            <Button
              size="sm"
              variant="danger"
              disabled={!running}
              loading={pendingEmergency === "hold"}
              title={running ? "Immediately hover in place and lock AI flight tools" : "Start a session to enable emergency controls"}
              onClick={() => void sendEmergency("hold")}
            >
              HOLD
            </Button>
            <Button
              size="sm"
              variant="danger"
              disabled={!running}
              loading={pendingEmergency === "land"}
              title={running ? "Immediately descend and land in place" : "Start a session to enable emergency controls"}
              onClick={() => void sendEmergency("land")}
            >
              LAND
            </Button>
            <Button
              size="sm"
              variant="danger"
              disabled={!running}
              loading={pendingEmergency === "rth"}
              title={running ? "Immediately return home and land" : "Start a session to enable emergency controls"}
              onClick={() => void sendEmergency("rth")}
            >
              HOME
            </Button>
          </div>
        </header>

        {/* Mobile live telemetry bar */}
        {running && (
          <dl
            aria-label="Mobile live telemetry"
            className="flex shrink-0 items-center justify-between gap-2 border-b border-border/70 px-3 py-1.5 font-mono text-[11.5px] text-secondary tabular-nums md:hidden"
          >
            <span>
              <span className="text-muted">ALT </span>
              <strong className="text-primary">
                {altM !== null ? `${altM.toFixed(1)}m` : "--"}
              </strong>
            </span>
            <span>
              <span className="text-muted">GND </span>
              <strong className="text-primary">
                {gndM !== null ? `${gndM.toFixed(1)}m` : "--"}
              </strong>
            </span>
            <span>
              <span className="text-muted">SPD </span>
              <strong className="text-primary">
                {spdMS !== null ? `${spdMS.toFixed(1)}` : "--"}
              </strong>
            </span>
            <span>
              <strong className="text-primary">{veh?.mode || "--"}</strong>
            </span>
            <span>
              <strong className="text-primary">
                {batPct !== null ? `${batPct.toFixed(0)}%` : "--"}
              </strong>
            </span>
          </dl>
        )}

        {(showOperatorLockBanner ||
          showLinkShaperBanner ||
          showBootstrapBanner ||
          Boolean(persistentError)) && (
          <div className="sticky top-14 z-20 shrink-0">
            {showOperatorLockBanner && (
              <StatusBanner
                tone="danger"
                title="Operator lock active"
                detail="AI flight tools are paused until the next mission or manual release."
                action={{
                  label: releasingLock ? "Releasing…" : "Release Lock",
                  onClick: () => {
                    setReleasingLock(true);
                    void manualMove("operator_release", {}).finally(() => setReleasingLock(false));
                  },
                }}
              />
            )}
            {showLinkShaperBanner && (
              <StatusBanner
                tone="warning"
                title={linkCut ? "AI link cut active" : `AI link latency active (${linkDelayMs} ms)`}
                detail="Telemetry and emergency HOLD / LAND / HOME stay live."
                action={{
                  label: restoringLink ? "Restoring…" : "Restore AI Link",
                  onClick: () => void handleRestoreLink(),
                }}
              />
            )}
            {showBootstrapBanner && (
              <StatusBanner tone="info" title="Downloading assets" detail={bootstrapProgress} />
            )}
            {persistentError && (
              <StatusBanner
                tone="warning"
                title={errorTitle}
                detail={errorDetail}
                onDismiss={() => setDismissedError(true)}
              />
            )}
          </div>
        )}

        <main
          className={
            lockDesktopViewport
              ? "flex min-h-0 flex-1 flex-col pb-[calc(4rem+env(safe-area-inset-bottom,0px))] lg:overflow-hidden lg:pb-0"
              : "flex flex-1 flex-col pb-[calc(4rem+env(safe-area-inset-bottom,0px))] md:pb-0"
          }
        >
          {nav === "flight" &&
            (!hasActiveSession ? (
              <div className="mx-auto flex w-full max-w-5xl flex-1 flex-col justify-center gap-6 px-5 py-9 sm:px-6 sm:py-10">
                <div>
                  <h1 className="text-[24px] font-semibold tracking-tight text-primary">Ready to fly</h1>
                  <p className="mt-1.5 text-[14.5px] text-secondary">
                    Launch a built-in 3D world to open live camera, map, manual controls, and AI missions, or attach an external simulator or real drone.
                  </p>
                </div>

                {builtinCap && !builtinCap.ready && (
                  <CapabilityRequirements
                    cap={builtinCap}
                    mode="inline"
                    onBootstrap={handleBootstrap}
                    bootstrapping={bootstrapping}
                  />
                )}

                <BuiltinScenesGrid
                  scenes={studioStatus?.scenes || []}
                  busy={sseState !== "live" || Boolean(launchingScene)}
                  launchingSceneName={launchingScene}
                  initialLimit={2}
                  onLaunchScene={(sc, seed) =>
                    void handleStartSession({ mode: "builtin_sim", scene: sc.name, seed })
                  }
                />

                <div className="flex flex-wrap items-center gap-2.5">
                  <Button onClick={() => setNav("worlds")}>More Simulators &amp; Drones</Button>
                  <Button variant="ghost" onClick={() => openSettings("ai")}>
                    AI &amp; Vision Settings
                  </Button>
                  <Button variant="ghost" onClick={() => setNav("system")}>
                    Status ({readyCoreCapsCount}/{coreCaps.length || 3})
                  </Button>
                </div>
              </div>
            ) : (
              <div className="grid min-h-0 flex-1 lg:grid-cols-[minmax(0,1.55fr)_minmax(360px,1fr)] lg:overflow-hidden">
                {/* Left Unified Stage */}
                <div className="flex min-h-0 min-w-0 flex-col overflow-hidden border-b border-border/70 lg:border-r lg:border-b-0">
                  <div className="flex shrink-0 items-center justify-between gap-3 border-b border-border/70 bg-surface px-5">
                    <div className="flex gap-6" role="tablist" aria-label="Flight stage view">
                      {(
                        [
                          { id: "camera", label: "Camera" },
                          { id: "depth", label: "Depth" },
                          { id: "3d", label: "3D View" },
                          { id: "map", label: "Map" },
                        ] as const
                      ).map((t) => (
                        <button
                          key={t.id}
                          type="button"
                          role="tab"
                          aria-selected={stageTab === t.id}
                          onClick={() => setStageTab(t.id)}
                          className={`border-b-2 py-3 text-[14px] font-medium transition-colors cursor-pointer ${
                            stageTab === t.id
                              ? "border-primary text-primary"
                              : "border-transparent text-secondary hover:text-primary"
                          }`}
                        >
                          {t.label}
                        </button>
                      ))}
                    </div>
                    <StopSessionButton
                      className="shrink-0"
                      disabled={sseState !== "live"}
                      loading={stoppingSession}
                      onClick={() => void handleStopSession()}
                    />
                  </div>

                  {stageTab === "map" ? (
                    <TacticalMap
                      token={token}
                      droneState={droneState}
                      liveMap={liveMap}
                      onFlyTo={(n, e) => void manualMove("goto", { pose: { north_m: n, east_m: e, up_m: 2.0 } })}
                      onUseInMission={(sel: MapSelection) => {
                        const desc =
                          sel.kind === "point"
                            ? `Fly to (${sel.point[0]}m north, ${sel.point[1]}m east) and inspect.`
                            : `Search area ${sel.label} (${sel.points.map(([n, e]) => `[${n},${e}]`).join(", ")}).`;
                        setMissionText(desc);
                        setFlightPanelTab("mission");
                      }}
                    />
                  ) : (
                    <VisualStage
                      token={token}
                      mode={stageTab}
                      studioStatus={studioStatus}
                      frame={frame}
                      events={events}
                      onSpectatorHeading={onSpectatorHeading}
                    />
                  )}
                  {(studioStatus?.autonomy?.control_system || autonomyStatus?.control_system) === "autonomy" &&
                    autonomyStatus && (
                      <AutonomyFlightBar
                        autonomy={{
                          ...autonomyStatus,
                          environment_mode:
                            studioStatus?.autonomy?.environment_mode || autonomyStatus.environment_mode,
                        }}
                      />
                    )}
                </div>

                {/* Right Flight Control Panel: Mission | Manual | Status | Settings */}
                <div className="flex min-h-[440px] flex-col bg-surface lg:min-h-0 lg:overflow-hidden">
                  <div className="flex shrink-0 items-center justify-between gap-2 border-b border-border/70 px-4">
                    <div className="flex gap-5" role="tablist" aria-label="Flight control panel">
                      <button
                        type="button"
                        role="tab"
                        aria-selected={flightPanelTab === "mission"}
                        onClick={() => setFlightPanelTab("mission")}
                        className={`border-b-2 py-3 text-[13.5px] font-medium transition-colors cursor-pointer ${
                          flightPanelTab === "mission"
                            ? "border-primary text-primary"
                            : "border-transparent text-secondary hover:text-primary"
                        }`}
                      >
                        Mission
                      </button>
                      <button
                        type="button"
                        role="tab"
                        aria-selected={flightPanelTab === "manual"}
                        onClick={() => setFlightPanelTab("manual")}
                        className={`border-b-2 py-3 text-[13.5px] font-medium transition-colors cursor-pointer ${
                          flightPanelTab === "manual"
                            ? "border-primary text-primary"
                            : "border-transparent text-secondary hover:text-primary"
                        }`}
                      >
                        Manual
                      </button>
                      <button
                        type="button"
                        role="tab"
                        aria-selected={flightPanelTab === "preflight"}
                        onClick={() => setFlightPanelTab("preflight")}
                        className={`inline-flex items-center gap-1.5 border-b-2 py-3 text-[13.5px] font-medium transition-colors cursor-pointer ${
                          flightPanelTab === "preflight"
                            ? "border-primary text-primary"
                            : "border-transparent text-secondary hover:text-primary"
                        }`}
                      >
                        <span>Status</span>
                        {preflightWorstStatus !== "idle" && <StatusDot status={preflightWorstStatus} />}
                      </button>
                      <button
                        type="button"
                        role="tab"
                        aria-selected={flightPanelTab === "settings"}
                        onClick={() => setFlightPanelTab("settings")}
                        className={`inline-flex items-center gap-1.5 border-b-2 py-3 text-[13.5px] font-medium transition-colors cursor-pointer ${
                          flightPanelTab === "settings"
                            ? "border-primary text-primary"
                            : "border-transparent text-secondary hover:text-primary"
                        }`}
                      >
                        <span>Settings</span>
                        {(linkCut || linkDelayMs > 0) && <StatusDot status={linkCut ? "danger" : "warn"} />}
                      </button>
                    </div>

                    {flightPanelTab === "mission" && (
                      <div className="flex items-center gap-2">
                        <Button
                          size="sm"
                          variant="ghost"
                          loading={resettingMission}
                          onClick={() => void handleResetMission()}
                        >
                          {!resettingMission && <RotateCcw size={13} />} {resettingMission ? "Resetting…" : "Reset"}
                        </Button>
                      </div>
                    )}
                  </div>

                  {flightPanelTab === "mission" && (
                    <MissionChatPanel
                      token={token}
                      events={events}
                      missionText={missionText}
                      onMissionTextChange={setMissionText}
                      onSendMission={sendMission}
                      onStopMission={handleStopMission}
                      sendingMission={sendingMission}
                      stoppingMission={stoppingMission}
                      activeAutonomySkill={autonomyStatus?.active_skill ?? null}
                      mcpClients={droneState?.mcp_clients || autonomyStatus?.mcp_clients || null}
                      mcpUrl={studioStatus?.mcp_url || null}
                      running={running}
                      prompts={
                        activeScene?.prompts || [
                          "Take off to 2 m, look around, and report what you see.",
                          "Return home and land on the AprilTag pad.",
                        ]
                      }
                      aiStatus={studioStatus?.ai_status}
                      onOpenSettings={openSettings}
                    />
                  )}

                  {flightPanelTab === "manual" && (
                    <ManualFlightPanel
                      token={token}
                      running={running}
                      autonomyStatus={autonomyStatus}
                      spectatorActive={running && stageTab === "3d" && Boolean(studioStatus?.spectator_url)}
                      spectatorHeadingReady={spectatorHeadingReady}
                      getSpectatorHeading={() => spectatorHeading.current}
                      droneHeading={droneState?.vehicle?.pose?.yaw_deg ?? liveMap?.heading_deg}
                      droneState={droneState}
                      onManualMove={manualMove}
                      emergency={emergency}
                      onEmergency={(a) => void sendEmergency(a)}
                      onOpenSettings={openSettings}
                      onUpdated={refreshStudio}
                    />
                  )}

                  {flightPanelTab === "preflight" && (
                    <PreflightPanel
                      items={preflight}
                      loading={loadingPreflight}
                      live={running}
                      onRefresh={() => void loadPreflight({ notify: true })}
                    />
                  )}

                  <FlightSettingsPanel
                    token={token}
                    active={flightPanelTab === "settings"}
                    running={running}
                    studioStatus={studioStatus}
                    onManualMove={manualMove}
                    onUpdated={refreshStudio}
                  />
                </div>
              </div>
            ))}

          {nav === "bench" && (
            <BenchmarksView token={token} studioStatus={studioStatus} events={events} />
          )}

          {nav === "worlds" && (
            <WorldsView
              token={token}
              studioStatus={studioStatus}
              caps={caps}
              bootstrapping={bootstrapping}
              stoppingSession={stoppingSession}
              onBootstrap={handleBootstrap}
              onStartSession={handleStartSession}
              onStopSession={handleStopSession}
            />
          )}

          {nav === "settings" && (
            <SettingsView
              focusSection={settingsTab}
              focusNonce={settingsFocusNonce}
              token={token}
              studioStatus={studioStatus}
              autonomyStatus={autonomyStatus}
              caps={caps}
              theme={theme}
              onChangeTheme={setTheme}
              onUpdated={refreshStudio}
            />
          )}

          {nav === "system" && (
            <SystemLogsView
              token={token}
              studioStatus={studioStatus}
              caps={caps}
              bootstrapping={bootstrapping}
              onBootstrap={handleBootstrap}
              onRefreshCaps={refreshCaps}
              onNavigate={setNav}
              onOpenSettings={openSettings}
            />
          )}
        </main>
      </div>

      <BottomTabBar
        nav={nav}
        onSelectNav={setNav}
        onOpenSettings={openSettings}
        running={running}
        stoppingSession={stoppingSession}
        targetLabel={
          sseState !== "live"
            ? "Disconnected"
            : studioStatus?.target_label || "Connected"
        }
        statusDotKind={statusDotKind}
        aiConfigured={Boolean(studioStatus?.ai_status.configured)}
        readyCapsCount={readyCoreCapsCount}
        totalCapsCount={coreCaps.length}
        theme={theme}
        onCycleTheme={cycleTheme}
        onStopSession={() => void handleStopSession()}
      />
    </div>
  );
}
