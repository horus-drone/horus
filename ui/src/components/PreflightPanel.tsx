import { RefreshCw } from "lucide-react";
import type { PreflightItem } from "../types";
import { Button } from "./common/Button";
import { StatusDot } from "./common/StatusDot";
import { StatusBadge } from "./common/Surface";

interface Props {
  items: PreflightItem[];
  loading: boolean;
  live: boolean;
  onRefresh: () => void;
}

export function PreflightPanel({ items, loading, live, onRefresh }: Props) {
  return (
    <div className="flex flex-1 flex-col gap-3 overflow-y-auto p-4">
      <div className="flex items-start justify-between gap-3">
        <p className="text-[13px] text-secondary">
          Live safety check of autopilot heartbeat, ToF proximity sensors, battery level, and camera stream freshness.
          {live && " Updates automatically while this tab is open."}
        </p>
        <div className="flex shrink-0 items-center gap-2">
          {live && <StatusDot status="ok" label="Live" />}
          <Button
            size="sm"
            variant="ghost"
            className="!h-8 !px-2"
            loading={loading}
            onClick={onRefresh}
            title="Check again now"
            aria-label="Check pre-flight now"
          >
            {!loading && <RefreshCw size={13} />}
          </Button>
        </div>
      </div>

      <div className="divide-y divide-border overflow-hidden rounded-[10px] border border-border bg-canvas">
        {items.map((item) => (
          <div key={item.id} className="flex items-center justify-between gap-3 px-4 py-3">
            <div className="min-w-0">
              <div className="text-[13.5px] font-medium text-primary">{item.label}</div>
              <div className="mt-0.5 text-[12.5px] text-secondary">{item.detail}</div>
            </div>
            <StatusBadge
              tone={item.status === "pass" ? "ok" : item.status === "warn" ? "warn" : "danger"}
              className="shrink-0"
            >
              {item.status}
            </StatusBadge>
          </div>
        ))}
        {items.length === 0 && (
          <div className="px-4 py-6 text-center text-[13.5px] text-muted">
            Start a session to see live status checks.
          </div>
        )}
      </div>
    </div>
  );
}
