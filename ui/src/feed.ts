import type { TimelineEvent } from "./types";

// A tool name without its MCP server prefix: "mcp__horus__takeoff" -> "takeoff".
export function shortTool(name: unknown): string {
  return String(name || "").replace(/^mcp__(horus|crew)__/, "");
}

// Who wrote an AI entry. A crew member's records carry its role ("safety_officer"); a helper's
// also carry its agent path ("planner/1/2"). The commander's carry neither: "" for those.
export function crewMember(ev: TimelineEvent): string {
  const role = typeof ev.role === "string" ? ev.role : "";
  if (!role) return "";
  const words = role.replace(/_/g, " ");
  const name = words.charAt(0).toUpperCase() + words.slice(1);
  const agent = typeof ev.agent === "string" ? ev.agent : "";
  const helper = /\/\d+(?:\/\d+)*$/.exec(agent);
  return helper ? `${name} helper ${helper[0].slice(1)}` : name;
}

// One line naming an event: "Planner · tool_use · takeoff", or "tool_use · takeoff".
export function eventHeading(ev: TimelineEvent): string {
  const member = crewMember(ev);
  const tool = shortTool(ev.tool);
  return [member, ev.kind, tool].filter(Boolean).join(" · ");
}

// The body text of a non-tool event, including the crew's own kinds.
export function eventText(ev: TimelineEvent): string {
  switch (ev.kind) {
    case "crew_load": {
      const percent = Math.round(Number(ev.ratio || 0) * 100);
      const proxy = ev.source === "proxy" ? " (character proxy)" : "";
      return `load ${String(ev.signal ?? "")}: ${percent}% of ${String(ev.limit ?? "")}${proxy}`;
    }
    case "crew_delegate": {
      const agents = Array.isArray(ev.agents) ? ev.agents.join(", ") : "";
      return `delegated ${String(ev.parts ?? 0)} part(s): ${agents}`;
    }
    default:
      return String(ev.text || ev.summary || ev.error || ev.action || ev.target_label || "");
  }
}
