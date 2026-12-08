import {
  AlertTriangle,
  ArrowDown,
  ArrowUp,
  Bot,
  Loader2,
  Sparkles,
  Square,
} from "lucide-react";
import {
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
  type FormEvent,
  type KeyboardEvent,
  type TouchEvent,
  type WheelEvent,
} from "react";
import { crewMember, eventText } from "../feed";
import { buildMissionGallery, buildToolCalls, isToolEventKind, type ToolCall } from "../lib/toolViz";
import type { AIStatus, McpClientsStatus, SettingsTab, TimelineEvent } from "../types";
import { MediaLightbox } from "./common/MediaLightbox";
import { OracleRayTraceCard } from "./OracleRayTraceCard";
import { loadAiViewUrl, ToolCallCard } from "./ToolCallCard";

interface Props {
  token?: string;
  events: TimelineEvent[];
  missionText: string;
  onMissionTextChange: (next: string) => void;
  onSendMission: (text: string) => Promise<void> | void;
  onStopMission?: () => Promise<void> | void;
  sendingMission: boolean;
  stoppingMission?: boolean;
  activeAutonomySkill?: string | null;
  mcpClients?: McpClientsStatus | null;
  mcpUrl?: string | null;
  running: boolean;
  prompts: string[];
  aiStatus?: AIStatus;
  onOpenSettings: (tab?: SettingsTab) => void;
}

type ChatItem =
  | { kind: "user"; id: number; text: string; time?: string }
  | {
      kind: "assistant";
      id: number;
      text: string;
      member: string;
      streaming?: boolean;
      time?: string;
    }
  | { kind: "thinking"; id: number; text: string; member: string }
  | { kind: "toolcall"; id: number; call: ToolCall }
  | {
      kind: "status";
      id: number;
      tone: "danger" | "warn" | "neutral";
      label: string;
      detail: string;
    };

const HIDDEN_KINDS = new Set([
  "view_captured",
  "studio_status",
  "bootstrap_progress",
  "link_shaper_updated",
  "mcp_init",
  "claude_code_started",
  "omp_started",
  "claude_code_finished",
  "omp_finished",
  "session_reset_requested",
]);

function extractMessageText(ev: TimelineEvent): string {
  if (ev.kind === "task_completed") {
    const res = ev.result;
    if (typeof res === "string" && res.trim()) return res.trim();
  }
  const txt = typeof ev.text === "string" ? ev.text.trim() : "";
  if (txt) return txt;
  return eventText(ev).trim();
}

function formatStatusDetail(detail: string): { summary: string; raw?: string } {
  const trimmed = detail.trim();
  if (!trimmed) return { summary: "" };
  const msgMatch = trimmed.match(/['"]message['"]\s*:\s*(['"])((?:\\.|(?!\1).)+)\1/);
  const codeMatch = trimmed.match(/Error code:\s*(\d{3})/i);
  if (msgMatch && msgMatch[2]) {
    const cleanMsg = msgMatch[2].replace(/\\'/g, "'").replace(/\\"/g, '"').replace(/\\n/g, "\n");
    const prefix = codeMatch ? `HTTP ${codeMatch[1]}: ` : "";
    return {
      summary: `${prefix}${cleanMsg}`,
      raw: trimmed !== `${prefix}${cleanMsg}` ? trimmed : undefined,
    };
  }
  return { summary: trimmed };
}

function isTurnInFlight(events: TimelineEvent[]): boolean {
  let active = false;
  for (const ev of events) {
    if (ev.kind === "task_accepted") {
      active = true;
    } else if (
      ev.kind === "task_completed" ||
      ev.kind === "task_stopped" ||
      ev.kind === "task_error" ||
      ev.kind === "final_result" ||
      ev.kind === "emergency" ||
      ev.kind === "session_reset_requested" ||
      ev.kind === "session_reset"
    ) {
      active = false;
    }
  }
  return active;
}

function buildChatItems(events: TimelineEvent[]): ChatItem[] {
  const items: ChatItem[] = [];
  let lastAssistantTextByMember = new Map<string, string>();
  // Tool calls are pre-paired (start + result + pictures) and inserted once, at
  // the position of their first event; their later events are skipped below.
  const toolCallByFirstEvent = new Map<number, ToolCall>();
  const allCalls = buildToolCalls(events);
  for (const call of allCalls) {
    toolCallByFirstEvent.set(call.firstEventId, call);
  }
  for (const ev of events) {
    if (HIDDEN_KINDS.has(ev.kind)) continue;
    const member = crewMember(ev);

    if (ev.kind === "task_accepted") {
      const text = String(ev.text || "").trim();
      if (text) {
        items.push({ kind: "user", id: ev.id, text, time: ev.time });
        lastAssistantTextByMember.clear();
      }
      continue;
    }

    if (ev.kind === "assistant_delta") {
      const chunk = String(ev.text || "");
      if (!chunk) continue;
      const prev = items[items.length - 1];
      if (prev && prev.kind === "assistant" && prev.streaming && prev.member === member) {
        prev.text += chunk;
      } else {
        items.push({ kind: "assistant", id: ev.id, text: chunk, member, streaming: true, time: ev.time });
      }
      continue;
    }

    if (ev.kind === "task_stopped") {
      const prev = items[items.length - 1];
      if (prev && prev.kind === "assistant" && prev.streaming) {
        prev.streaming = false;
      }
      items.push({
        kind: "status",
        id: ev.id,
        tone: "neutral",
        label: "Stopped",
        detail: String(ev.summary || "AI response stopped by operator; drone hovering."),
      });
      continue;
    }

    if (ev.kind === "assistant_text" || ev.kind === "final_result" || ev.kind === "task_completed") {
      const text = extractMessageText(ev);
      if (!text) continue;
      const prev = items[items.length - 1];
      if (prev && prev.kind === "assistant" && prev.streaming && prev.member === member) {
        prev.text = text;
        prev.streaming = false;
        lastAssistantTextByMember.set(member, text);
        continue;
      }
      if (lastAssistantTextByMember.get(member) === text) {
        continue;
      }
      lastAssistantTextByMember.set(member, text);
      items.push({ kind: "assistant", id: ev.id, text, member, time: ev.time });
      continue;
    }

    if (ev.kind === "thinking") {
      const text = String(ev.text || "").trim();
      if (!text) continue;
      const prev = items[items.length - 1];
      if (prev && prev.kind === "thinking" && prev.member === member) {
        prev.text += `\n${text}`;
      } else {
        items.push({ kind: "thinking", id: ev.id, text, member });
      }
      continue;
    }

    if (isToolEventKind(ev.kind)) {
      const call = toolCallByFirstEvent.get(ev.id);
      if (call) items.push({ kind: "toolcall", id: ev.id, call });
      continue;
    }

    const detail = eventText(ev).trim();
    const isDanger =
      ev.kind === "emergency" ||
      ev.kind === "task_error" ||
      ev.kind === "crew_error" ||
      ev.kind === "auto_rth" ||
      ev.kind.endsWith("_error");
    const isWarn =
      ev.kind === "link_lost" ||
      ev.kind === "pilot_override" ||
      ev.kind === "precision_landing_stalled" ||
      ev.kind.endsWith("_timeout");
    items.push({
      kind: "status",
      id: ev.id,
      tone: isDanger ? "danger" : isWarn ? "warn" : "neutral",
      label: ev.kind.replace(/_/g, " "),
      detail,
    });
  }

  return items;
}

export function MissionChatPanel({
  token = "",
  events,
  missionText,
  onMissionTextChange,
  onSendMission,
  onStopMission,
  sendingMission,
  stoppingMission = false,
  activeAutonomySkill = null,
  mcpClients = null,
  mcpUrl = null,
  running,
  prompts,
  aiStatus,
  onOpenSettings,
}: Props) {
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const contentRef = useRef<HTMLDivElement | null>(null);
  const formRef = useRef<HTMLFormElement | null>(null);
  const inputId = useId();
  // Auto-scroll ("follow the latest entry") starts on and is released only by
  // the user's own scrolling (wheel up, touch drag towards older entries, or
  // dragging the scrollbar away from the bottom); our own programmatic jumps
  // to the bottom never release it. followRef mirrors the state for handlers
  // and observers that must not re-subscribe when it changes.
  const [following, setFollowingState] = useState(true);
  const followRef = useRef(true);
  const lastProgrammaticScrollRef = useRef(0);
  const touchLastYRef = useRef<number | null>(null);
  const setFollowing = (value: boolean) => {
    followRef.current = value;
    setFollowingState(value);
  };
  const scrollToBottom = () => {
    const el = scrollRef.current;
    if (!el) return;
    lastProgrammaticScrollRef.current = performance.now();
    el.scrollTop = el.scrollHeight;
  };
  const [showSuggestions, setShowSuggestions] = useState(false);

  const chatItems = useMemo(() => buildChatItems(events.slice(-160)), [events]);
  const turnActive = useMemo(() => isTurnInFlight(events.slice(-160)), [events]);

  // Mission-wide picture gallery (UVDB MediaLightbox): every returned picture in
  // chat order, titled by its caption, browsable from any picture click.
  const galleryCalls = useMemo(
    () => chatItems.flatMap((item) => (item.kind === "toolcall" ? [item.call] : [])),
    [chatItems],
  );
  const galleryViewIdsKey = galleryCalls.flatMap((c) => c.views.map((v) => v.viewId)).join(",");
  const [galleryUrls, setGalleryUrls] = useState<Record<string, string>>({});
  const [lightboxIndex, setLightboxIndex] = useState<number | null>(null);
  useEffect(() => {
    if (!token || !galleryViewIdsKey) return;
    let active = true;
    for (const viewId of galleryViewIdsKey.split(",")) {
      loadAiViewUrl(token, viewId)
        .then((url) => {
          if (active) setGalleryUrls((prev) => (prev[viewId] === url ? prev : { ...prev, [viewId]: url }));
        })
        .catch(() => {});
    }
    return () => {
      active = false;
    };
  }, [token, galleryViewIdsKey]);
  const galleryItems = useMemo(() => buildMissionGallery(galleryCalls, galleryUrls), [galleryCalls, galleryUrls]);
  const openGalleryAt = (viewId: string) => {
    const idx = galleryItems.findIndex((item) => item.viewId === viewId);
    if (idx >= 0) setLightboxIndex(idx);
  };
  const canStop = Boolean(onStopMission && (turnActive || sendingMission || Boolean(activeAutonomySkill)));
  const lastItem = chatItems[chatItems.length - 1];
  const isStreamingBubble = Boolean(lastItem && lastItem.kind === "assistant" && lastItem.streaming);
  // Follow on every chat change while pinned to the bottom. The ResizeObserver
  // covers height changes that arrive without an event change (pictures
  // loading into cards, expanded cards/details, fonts settling), which a
  // signature over the last item alone misses. Instant jumps (not smooth
  // scrollIntoView) so a follow can never be interrupted mid-animation by the
  // next entry or read as the user scrolling away.
  useEffect(() => {
    if (followRef.current) scrollToBottom();
  }, [chatItems, turnActive]);

  useEffect(() => {
    scrollToBottom();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    const content = contentRef.current;
    if (!content) return;
    const observer = new ResizeObserver(() => {
      if (followRef.current) scrollToBottom();
    });
    observer.observe(content);
    return () => observer.disconnect();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const handleScroll = () => {
    const el = scrollRef.current;
    if (!el) return;
    const distance = el.scrollHeight - el.scrollTop - el.clientHeight;
    if (distance < 48) {
      if (!followRef.current) setFollowing(true);
      return;
    }
    // Away from the bottom: release the follow, unless this burst of scroll
    // events belongs to our own programmatic jump just now.
    if (followRef.current && performance.now() - lastProgrammaticScrollRef.current > 250) {
      setFollowing(false);
    }
  };

  const handleWheel = (e: WheelEvent) => {
    if (e.deltaY < 0) setFollowing(false);
  };

  const handleTouchStart = (e: TouchEvent) => {
    touchLastYRef.current = e.touches[0]?.clientY ?? null;
  };

  const handleTouchMove = (e: TouchEvent) => {
    const lastY = touchLastYRef.current;
    const currentY = e.touches[0]?.clientY;
    if (lastY == null || currentY == null) return;
    // Finger moving down drags the content towards older entries.
    if (currentY > lastY) setFollowing(false);
    touchLastYRef.current = currentY;
  };

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    const trimmed = missionText.trim();
    if (!trimmed || !running || sendingMission) return;
    setFollowing(true);
    setShowSuggestions(false);
    void onSendMission(trimmed);
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      formRef.current?.requestSubmit();
      return;
    }
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (e.nativeEvent.isComposing || e.keyCode === 229) {
        return;
      }
      formRef.current?.requestSubmit();
    }
  };

  return (
    <div className="relative flex min-h-0 flex-1 flex-col bg-surface">
      {/* Live MCP Status Bar */}
      {running && (
        <div className="flex shrink-0 items-center justify-between gap-2 border-b border-border bg-canvas/70 px-4 py-1.5 text-[11.5px]">
          <div className="flex min-w-0 items-center gap-2">
            <span
              className={`h-2 w-2 shrink-0 rounded-full ${
                mcpClients?.external_active
                  ? "animate-pulse bg-emerald-500"
                  : mcpClients?.external_connected
                    ? "bg-emerald-500"
                    : "bg-muted/60"
              }`}
            />
            <span className="truncate font-mono text-secondary">
              {mcpClients?.external_active
                ? `External MCP Active | ${mcpClients.active_client || "external-mcp"} | ${mcpClients.active_tool || "running"}`
                : mcpClients?.external_connected
                  ? `External MCP Connected | ${mcpClients.clients?.[0]?.client || "external-mcp"} (${mcpClients.total_external_calls} call${mcpClients.total_external_calls === 1 ? "" : "s"})`
                  : `MCP Ready${mcpUrl ? ` | ${mcpUrl}` : ""}`}
            </span>
          </div>
          <button
            type="button"
            onClick={() => onOpenSettings("mcp")}
            className="shrink-0 font-medium text-muted hover:text-primary cursor-pointer"
          >
            Connect MCP
          </button>
        </div>
      )}

      {/* GTA V Ray Tracing picker & box state legend (only shown when GTA oracle is active) */}
      {token && <OracleRayTraceCard token={token} running={running} />}

      {/* Scrollable chat thread (chronological: oldest top -> newest bottom) */}
      <div
        ref={scrollRef}
        onScroll={handleScroll}
        onWheel={handleWheel}
        onTouchStart={handleTouchStart}
        onTouchMove={handleTouchMove}
        className="min-h-0 flex-1 overflow-y-auto"
      >
        <div ref={contentRef} className="flex min-h-full flex-col gap-3 px-4 py-4">
        {chatItems.length === 0 ? (
          <div className="my-auto flex flex-col items-center gap-4 px-3 py-6 text-center">
            <div className="flex h-10 w-10 items-center justify-center rounded-full border border-border bg-canvas text-primary shadow-xs">
              <Bot size={18} strokeWidth={1.7} />
            </div>
            <div className="max-w-sm">
              <p className="text-[15px] font-semibold tracking-tight text-primary">HORUS AI Pilot</p>
              <p className="mt-1 text-[13px] text-secondary">
                Describe a flight goal in plain language, or pick a starter mission below.
              </p>
            </div>
            <div className="flex w-full max-w-md flex-col gap-1.5">
              {prompts.map((prompt) => (
                <button
                  key={prompt}
                  type="button"
                  disabled={!running || sendingMission}
                  onClick={() => void onSendMission(prompt)}
                  className="flex items-center justify-between gap-2 rounded-[10px] border border-border bg-canvas px-3.5 py-2.5 text-left text-[13px] text-secondary transition-colors hover:border-border-strong hover:text-primary active:bg-hover disabled:opacity-50 cursor-pointer"
                >
                  <span>{prompt}</span>
                  <ArrowUp size={13} className="shrink-0 rotate-45 text-muted" />
                </button>
              ))}
            </div>
          </div>
        ) : (
          chatItems.map((item) => {
            if (item.kind === "user") {
              return (
                <div key={item.id} className="flex justify-end pl-10">
                  <div className="max-w-[85%] rounded-[16px] rounded-br-[4px] bg-accent px-3.5 py-2.5 text-[13.5px] leading-relaxed text-on-accent whitespace-pre-wrap shadow-xs">
                    {item.text}
                  </div>
                </div>
              );
            }

            if (item.kind === "assistant") {
              return (
                <div key={item.id} className="flex items-start gap-2.5 pr-6">
                  <div className="mt-0.5 flex h-6 w-6 shrink-0 items-center justify-center rounded-full border border-border bg-canvas text-secondary">
                    <Bot size={13} strokeWidth={1.8} />
                  </div>
                  <div className="min-w-0 flex-1">
                    {item.member && (
                      <div className="mb-1 text-[11px] font-semibold uppercase tracking-wide text-crew">
                        {item.member}
                      </div>
                    )}
                    <div className="rounded-[16px] rounded-tl-[4px] border border-border bg-canvas px-3.5 py-2.5 text-[13.5px] leading-relaxed text-primary whitespace-pre-wrap">
                      {item.text}
                      {item.streaming && (
                        <span className="ml-1 inline-block h-3 w-1.5 animate-pulse rounded-xs bg-secondary align-middle" />
                      )}
                    </div>
                  </div>
                </div>
              );
            }

            if (item.kind === "thinking") {
              return (
                <div key={item.id} className="pl-8.5 pr-6">
                  <details className="horus-accordion rounded-[10px] border border-border/80 bg-canvas/60 text-[12.5px] text-secondary">
                    <summary className="px-3 py-1.5 font-medium text-muted">
                      {item.member ? `${item.member} · Thought process` : "Thought process"}
                    </summary>
                    <div className="border-t border-border/70 px-3 py-2 text-[12px] leading-relaxed text-muted whitespace-pre-wrap">
                      {item.text}
                    </div>
                  </details>
                </div>
              );
            }

            if (item.kind === "toolcall") {
              return (
                <ToolCallCard
                  key={item.id}
                  token={token}
                  call={item.call}
                  onOpenGallery={openGalleryAt}
                />
              );
            }

            if (item.tone === "danger" || item.tone === "warn") {
              const formatted = formatStatusDetail(item.detail);
              const isDanger = item.tone === "danger";
              return (
                <div key={item.id} className="px-1">
                  <div
                    className={`rounded-[10px] border px-3.5 py-2.5 text-[13px] leading-relaxed shadow-xs ${
                      isDanger
                        ? "border-red-500/40 bg-red-500/10 text-red-900 dark:border-red-400/35 dark:bg-red-500/15 dark:text-red-100"
                        : "border-amber-500/40 bg-amber-500/10 text-amber-950 dark:border-amber-400/35 dark:bg-amber-500/15 dark:text-amber-100"
                    }`}
                  >
                    <div className="flex items-start gap-2">
                      <AlertTriangle
                        size={15}
                        className={`mt-0.5 shrink-0 ${
                          isDanger
                            ? "text-red-600 dark:text-red-300"
                            : "text-amber-600 dark:text-amber-300"
                        }`}
                      />
                      <div className="min-w-0 flex-1">
                        <div className="font-semibold capitalize">{item.label}</div>
                        {formatted.summary && (
                          <p className="mt-1 whitespace-pre-wrap break-words text-[12.5px] leading-relaxed">
                            {formatted.summary}
                          </p>
                        )}
                        {formatted.raw && (
                          <details className="mt-2">
                            <summary className="cursor-pointer select-none text-[11.5px] font-medium opacity-80 hover:opacity-100">
                              Technical details
                            </summary>
                            <pre className="mt-1.5 overflow-x-auto rounded-[6px] border border-border bg-canvas/80 p-2 font-mono text-[11px] whitespace-pre-wrap break-all text-primary">
                              {formatted.raw}
                            </pre>
                          </details>
                        )}
                      </div>
                    </div>
                  </div>
                </div>
              );
            }

            return (
              <div key={item.id} className="flex justify-center px-2">
                <div className="inline-flex max-w-full flex-wrap items-center gap-1.5 rounded-[10px] border border-border bg-canvas px-3 py-1.5 text-[12px] text-secondary">
                  <span className="font-medium capitalize">{item.label}</span>
                  {item.detail && (
                    <span className="whitespace-pre-wrap break-words opacity-85">{item.detail}</span>
                  )}
                </div>
              </div>
            );
          })
        )}

        {turnActive && !isStreamingBubble && (
          <div className="flex items-center gap-2 px-1 text-[12.5px] text-secondary">
            <Loader2 size={14} className="animate-spin text-accent" />
            <span>HORUS AI is working on your request…</span>
          </div>
        )}

        </div>
      </div>

      {/* Scroll-to-latest floating pill when user scrolled up */}
      {!following && chatItems.length > 0 && (
        <div className="pointer-events-none absolute inset-x-0 bottom-[136px] flex justify-center">
          <button
            type="button"
            onClick={() => {
              setFollowing(true);
              scrollToBottom();
            }}
            className="pointer-events-auto inline-flex items-center gap-1 rounded-full border border-border bg-canvas px-3 py-1 text-[12px] font-medium text-primary shadow-md hover:bg-hover cursor-pointer"
          >
            <ArrowDown size={12} /> Latest
          </button>
        </div>
      )}

      {/* Modern bottom chat composer */}
      <div className="shrink-0 border-t border-border bg-surface px-4 py-3">
        {showSuggestions && chatItems.length > 0 && (
          <div className="mb-2.5 flex flex-wrap gap-1.5">
            {prompts.map((prompt) => (
              <button
                key={prompt}
                type="button"
                disabled={!running || sendingMission}
                onClick={() => {
                  setShowSuggestions(false);
                  void onSendMission(prompt);
                }}
                className="rounded-[8px] border border-border bg-canvas px-2.5 py-1.5 text-left text-[12px] text-secondary transition-colors hover:border-border-strong hover:text-primary cursor-pointer"
              >
                {prompt}
              </button>
            ))}
          </div>
        )}

        <form
          ref={formRef}
          onSubmit={handleSubmit}
          className="flex flex-col rounded-[14px] border border-border bg-canvas px-3 pt-2.5 pb-2 transition-[border-color,box-shadow] duration-150 focus-within:border-border-strong focus-within:shadow-[0_0_0_3px_rgb(var(--ch-accent)/0.08)]"
        >
          <label htmlFor={inputId} className="sr-only">
            Mission prompt
          </label>
          <textarea
            id={inputId}
            rows={2}
            value={missionText}
            onChange={(e) => onMissionTextChange(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="Message HORUS AI pilot… (Enter to send, Shift+Enter for newline)"
            className="max-h-36 w-full resize-none border-0 bg-transparent p-0 text-[13.5px] leading-relaxed text-primary placeholder:text-muted focus:outline-none focus-visible:!outline-none"
          />
          <div className="mt-2 flex items-center justify-between gap-2 pt-1">
            <div className="flex min-w-0 items-center gap-2">
              <button
                type="button"
                onClick={() => onOpenSettings("ai")}
                className="truncate text-[12px] text-muted transition-colors hover:text-primary cursor-pointer"
              >
                {aiStatus?.configured
                  ? `${aiStatus.provider} · ${aiStatus.model}`
                  : "Configure AI provider →"}
              </button>
              {chatItems.length > 0 && prompts.length > 0 && (
                <button
                  type="button"
                  title="Quick mission prompts"
                  onClick={() => setShowSuggestions((v) => !v)}
                  className={`inline-flex h-6 items-center gap-1 rounded-[6px] px-1.5 text-[11.5px] transition-colors cursor-pointer ${
                    showSuggestions ? "bg-hover text-primary" : "text-muted hover:bg-hover hover:text-primary"
                  }`}
                >
                  <Sparkles size={11} /> Prompts
                </button>
              )}
            </div>
            {canStop ? (
              <button
                type="button"
                aria-label="Stop AI"
                title="Stop AI and hover drone"
                disabled={stoppingMission}
                onClick={() => void onStopMission?.()}
                className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-danger text-white transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-50 cursor-pointer"
              >
                {stoppingMission ? (
                  <Loader2 size={14} className="animate-spin" />
                ) : (
                  <Square size={11} fill="currentColor" strokeWidth={2} />
                )}
              </button>
            ) : (
              <button
                type="submit"
                aria-label="Send mission"
                disabled={!missionText.trim() || !running || sendingMission}
                className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-accent text-on-accent transition-opacity hover:opacity-90 disabled:cursor-not-allowed disabled:opacity-35 cursor-pointer"
              >
                {sendingMission ? <Loader2 size={14} className="animate-spin" /> : <ArrowUp size={15} />}
              </button>
            )}
          </div>
        </form>
      </div>
      <MediaLightbox
        items={galleryItems}
        activeIndex={lightboxIndex}
        onIndexChange={setLightboxIndex}
        fallbackTitle="Camera pictures"
      />
    </div>
  );
}
