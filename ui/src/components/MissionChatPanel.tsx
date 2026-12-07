import {
  AlertTriangle,
  ArrowDown,
  ArrowUp,
  Bot,
  Eye,
  Loader2,
  Sparkles,
  Square,
  Wrench,
} from "lucide-react";
import { useEffect, useId, useMemo, useRef, useState, type FormEvent, type KeyboardEvent } from "react";
import { crewMember, eventText, shortTool } from "../feed";
import type { AIStatus, McpClientsStatus, SettingsTab, TimelineEvent } from "../types";
import { OracleRayTraceCard } from "./OracleRayTraceCard";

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
  onOpenAiViews: () => void;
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
  | {
      kind: "tools";
      id: number;
      member: string;
      steps: Array<{ id: number; label: string; isError: boolean; raw: TimelineEvent }>;
    }
  | { kind: "aiview"; id: number; tool: string; member: string }
  | {
      kind: "status";
      id: number;
      tone: "danger" | "warn" | "neutral";
      label: string;
      detail: string;
    };

const HIDDEN_KINDS = new Set([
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

    if (
      ev.kind === "tool_use" ||
      ev.kind === "tool_result" ||
      ev.kind === "mcp_tool_start" ||
      ev.kind === "mcp_tool_result"
    ) {
      const data = (ev.data || {}) as Record<string, unknown>;
      const isExt = ev.kind === "mcp_tool_start" || ev.kind === "mcp_tool_result";
      const isStart = ev.kind === "tool_use" || ev.kind === "mcp_tool_start";
      const toolName = String(isExt ? data.tool || "" : ev.tool || "");
      const extClient = isExt ? String(data.client || "external-mcp") : "";
      const stepMember = isExt ? `External MCP (${extClient})` : member;
      const latSuffix =
        isExt && !isStart && typeof data.latency_ms === "number"
          ? ` (${Math.round(data.latency_ms)} ms)`
          : "";
      const label = isStart
        ? shortTool(toolName) || "tool"
        : `${String(ev.summary || shortTool(toolName) || "result")}${latSuffix}`;
      const isError = Boolean(isExt ? data.is_error : ev.is_error);
      const step = { id: ev.id, label, isError, raw: ev };
      const prev = items[items.length - 1];
      if (prev && prev.kind === "tools" && prev.member === stepMember) {
        prev.steps.push(step);
      } else {
        items.push({ kind: "tools", id: ev.id, member: stepMember, steps: [step] });
      }
      continue;
    }

    if (ev.kind === "ai_view") {
      items.push({
        kind: "aiview",
        id: ev.id,
        tool: shortTool(ev.tool) || "get_frame",
        member,
      });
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
  onOpenAiViews,
}: Props) {
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const anchorRef = useRef<HTMLDivElement | null>(null);
  const formRef = useRef<HTMLFormElement | null>(null);
  const inputId = useId();
  const [atBottom, setAtBottom] = useState(true);
  const [showSuggestions, setShowSuggestions] = useState(false);

  const chatItems = useMemo(() => buildChatItems(events.slice(-160)), [events]);
  const turnActive = useMemo(() => isTurnInFlight(events.slice(-160)), [events]);
  const canStop = Boolean(onStopMission && (turnActive || sendingMission || Boolean(activeAutonomySkill)));
  const lastItem = chatItems[chatItems.length - 1];
  const isStreamingBubble = Boolean(lastItem && lastItem.kind === "assistant" && lastItem.streaming);
  const lastSignature = `${chatItems.length}:${lastItem?.id ?? 0}:${
    lastItem && "text" in lastItem ? lastItem.text.length : 0
  }:${turnActive ? 1 : 0}`;

  useEffect(() => {
    if (typeof CSS === "undefined" || !CSS.supports("scroll-initial-target", "nearest")) {
      anchorRef.current?.scrollIntoView({ behavior: "instant", block: "end" });
    }
  }, []);

  useEffect(() => {
    if (!atBottom) return;
    anchorRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [lastSignature, atBottom]);

  const handleScroll = () => {
    const el = scrollRef.current;
    if (!el) return;
    const distance = el.scrollHeight - el.scrollTop - el.clientHeight;
    setAtBottom(distance < 48);
  };

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    const trimmed = missionText.trim();
    if (!trimmed || !running || sendingMission) return;
    setAtBottom(true);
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
        className="flex min-h-0 flex-1 flex-col gap-3 overflow-y-auto px-4 py-4"
      >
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

            if (item.kind === "tools") {
              const toolNames = Array.from(
                new Set(
                  item.steps
                    .filter((s) => s.raw.kind === "tool_use" || s.raw.kind === "mcp_tool_start")
                    .map((s) => {
                      const d = (s.raw.data || {}) as Record<string, unknown>;
                      return shortTool(String(s.raw.kind === "mcp_tool_start" ? d.tool || "" : s.raw.tool || ""));
                    })
                    .filter(Boolean),
                ),
              );
              const hasError = item.steps.some((s) => s.isError);
              const summaryLabel =
                toolNames.length > 0
                  ? toolNames.slice(0, 3).join(", ") + (toolNames.length > 3 ? ` +${toolNames.length - 3}` : "")
                  : `${item.steps.length} tool event${item.steps.length === 1 ? "" : "s"}`;
              return (
                <div key={item.id} className="pl-8.5 pr-6">
                  <details className="horus-accordion rounded-[10px] border border-border bg-canvas text-[12.5px]">
                    <summary className="px-3 py-1.5 text-secondary">
                      <Wrench size={12} className={hasError ? "text-danger" : "text-muted"} />
                      <span className="truncate font-mono text-[12px]">
                        {item.member ? `${item.member}: ` : ""}
                        {summaryLabel}
                      </span>
                      <span className="ml-auto font-mono text-[11px] text-muted">{item.steps.length}</span>
                    </summary>
                    <div className="divide-y divide-border border-t border-border">
                      {item.steps.map((step) => (
                        <details key={step.id} className="px-3 py-1.5">
                          <summary className="cursor-pointer font-mono text-[11.5px] text-secondary">
                            <span className={step.isError ? "text-danger" : ""}>
                              {step.raw.kind === "tool_use" || step.raw.kind === "mcp_tool_start"
                                ? `→ ${step.label}`
                                : `← ${step.label}`}
                            </span>
                          </summary>
                          <pre className="mt-1.5 overflow-x-auto rounded-[6px] bg-surface p-2 font-mono text-[11px] text-muted">
                            {JSON.stringify(step.raw, null, 2)}
                          </pre>
                        </details>
                      ))}
                    </div>
                  </details>
                </div>
              );
            }

            if (item.kind === "aiview") {
              return (
                <div key={item.id} className="pl-8.5">
                  <button
                    type="button"
                    onClick={onOpenAiViews}
                    className="inline-flex items-center gap-1.5 rounded-full border border-border bg-canvas px-2.5 py-1 text-[11.5px] text-secondary transition-colors hover:border-border-strong hover:text-primary cursor-pointer"
                  >
                    <Eye size={12} className="text-muted" />
                    <span>
                      {item.member ? `${item.member} ` : "AI "}viewed camera ({item.tool})
                    </span>
                  </button>
                </div>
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

        <div ref={anchorRef} className="chat-bottom-anchor h-px w-full shrink-0" />
      </div>

      {/* Scroll-to-latest floating pill when user scrolled up */}
      {!atBottom && chatItems.length > 0 && (
        <div className="pointer-events-none absolute inset-x-0 bottom-[136px] flex justify-center">
          <button
            type="button"
            onClick={() => {
              setAtBottom(true);
              anchorRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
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

        {mcpClients?.external_active && (
          <div className="mb-2 rounded-[8px] border border-amber-500/40 bg-amber-500/10 px-3 py-1.5 text-[11.5px] text-amber-800 dark:text-amber-300">
            External MCP ({mcpClients.active_client || "external-mcp"}) is executing{" "}
            <code className="font-mono">{mcpClients.active_tool}</code>. Sending a prompt will take control.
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
    </div>
  );
}
