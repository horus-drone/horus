import { Check, ChevronDown, RefreshCw, Search, X } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import type { AiModelOption } from "../../types";
import { Button } from "./Button";

interface Props {
  value: string;
  defaultModel: string;
  options: AiModelOption[];
  loading?: boolean;
  onChange: (modelId: string) => void;
  onRefresh?: () => void;
  statusHint?: string | null;
}

export function ModelCombobox({
  value,
  defaultModel,
  options,
  loading = false,
  onChange,
  onRefresh,
  statusHint,
}: Props) {
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const containerRef = useRef<HTMLDivElement>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const [panelPos, setPanelPos] = useState<{ top: number; left: number; width: number } | null>(
    null
  );
  const searchRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (!open) return;
    setQuery("");
    const timer = window.setTimeout(() => searchRef.current?.focus(), 10);
    const onPointerDown = (e: MouseEvent) => {
      if (containerRef.current && !containerRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpen(false);
    };
    // The panel is fixed-positioned (so it overlays scrollable ancestors such
    // as the provider dialog instead of clipping inside them); close it when
    // the trigger moves out from under its measured position.
    const onScrollOrResize = (e: Event) => {
      if (e.target instanceof Node && containerRef.current?.contains(e.target)) return;
      setOpen(false);
    };
    window.addEventListener("mousedown", onPointerDown);
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("scroll", onScrollOrResize, true);
    window.addEventListener("resize", onScrollOrResize);
    return () => {
      window.clearTimeout(timer);
      window.removeEventListener("mousedown", onPointerDown);
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("scroll", onScrollOrResize, true);
      window.removeEventListener("resize", onScrollOrResize);
    };
  }, [open]);

  const selectedOption = useMemo(
    () => options.find((o) => o.id === value) || null,
    [options, value],
  );

  const trimmedQuery = query.trim();
  const qLow = trimmedQuery.toLowerCase();

  const filtered = useMemo(() => {
    if (!qLow) return options;
    return options.filter(
      (o) => o.id.toLowerCase().includes(qLow) || o.label.toLowerCase().includes(qLow),
    );
  }, [options, qLow]);

  const showDefaultOption =
    !qLow ||
    "default".includes(qLow) ||
    (defaultModel && defaultModel.toLowerCase().includes(qLow));

  const exactMatchExists =
    Boolean(trimmedQuery) &&
    (options.some((o) => o.id.toLowerCase() === qLow) ||
      (defaultModel && defaultModel.toLowerCase() === qLow));

  const triggerTitle = value
    ? selectedOption?.label || value
    : defaultModel
      ? `Default (${defaultModel})`
      : "Provider default";

  const handleSelect = (nextId: string) => {
    onChange(nextId);
    setOpen(false);
  };

  return (
    <div ref={containerRef} className="relative">
      <div className="flex items-center gap-1.5">
        <button
          ref={triggerRef}
          type="button"
          onClick={() => {
            if (!open) {
              const rect = triggerRef.current?.getBoundingClientRect();
              if (rect) {
                const estHeight = 330;
                const below = window.innerHeight - rect.bottom;
                const top =
                  below < estHeight + 12 && rect.top > estHeight + 12
                    ? rect.top - estHeight - 6
                    : rect.bottom + 6;
                setPanelPos({ top, left: rect.left, width: rect.width });
              }
            }
            setOpen((v) => !v);
          }}
          aria-expanded={open}
          className="flex h-9 min-w-0 flex-1 items-center justify-between gap-2 rounded-control border border-border bg-canvas px-3 text-left text-[13.5px] text-primary transition-colors hover:border-border-strong focus:border-accent focus:outline-none cursor-pointer"
        >
          <span className="truncate font-mono text-[13px]">{triggerTitle}</span>
          <ChevronDown
            size={14}
            className={`shrink-0 text-muted transition-transform ${open ? "rotate-180" : ""}`}
          />
        </button>

        {onRefresh && (
          <Button
            size="sm"
            className="!h-9 !w-9 !px-0 shrink-0"
            loading={loading}
            onClick={onRefresh}
            title="Refresh live model list"
            aria-label="Refresh live model list"
          >
            {!loading && <RefreshCw size={13} />}
          </Button>
        )}
      </div>

      {open && (
        <div
          className="z-50 overflow-hidden rounded-card border border-border bg-surface shadow-overlay"
          style={
            panelPos
              ? { position: "fixed", top: panelPos.top, left: panelPos.left, width: panelPos.width }
              : undefined
          }
        >
          <div className="flex items-center gap-2 border-b border-border bg-canvas px-3 py-2">
            <Search size={14} className="shrink-0 text-muted" />
            <input
              ref={searchRef}
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") {
                  e.preventDefault();
                  if (filtered.length > 0) {
                    handleSelect(filtered[0].id);
                  } else if (trimmedQuery) {
                    handleSelect(trimmedQuery);
                  }
                }
              }}
              placeholder={
                options.length > 0 ? `Search ${options.length} models or type custom ID...` : "Type model ID..."
              }
              className="w-full bg-transparent text-[13px] text-primary placeholder:text-muted focus:outline-none"
            />
            {query && (
              <button
                type="button"
                onClick={() => setQuery("")}
                className="text-muted hover:text-primary cursor-pointer"
                aria-label="Clear filter"
              >
                <X size={13} />
              </button>
            )}
          </div>

          <div className="max-h-64 overflow-y-auto py-1">
            {showDefaultOption && (
              <button
                type="button"
                onClick={() => handleSelect("")}
                className={`flex w-full items-center justify-between gap-2 px-3 py-2 text-left text-[13px] transition-colors cursor-pointer ${
                  value === "" ? "bg-raised text-primary font-medium" : "text-secondary hover:bg-hover hover:text-primary"
                }`}
              >
                <div className="min-w-0 truncate">
                  <span>Default</span>
                  {defaultModel && (
                    <span className="ml-1.5 font-mono text-[12px] text-muted">({defaultModel})</span>
                  )}
                </div>
                {value === "" && <Check size={14} className="shrink-0 text-accent" />}
              </button>
            )}

            {filtered.map((opt) => {
              const active = opt.id === value;
              const showSubId = opt.label !== opt.id;
              return (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => handleSelect(opt.id)}
                  className={`flex w-full items-center justify-between gap-2 px-3 py-2 text-left text-[13px] transition-colors cursor-pointer ${
                    active ? "bg-raised text-primary font-medium" : "text-secondary hover:bg-hover hover:text-primary"
                  }`}
                >
                  <div className="min-w-0 flex-1">
                    <div className="truncate text-[13px] text-primary">{showSubId ? opt.label : opt.id}</div>
                    {showSubId && <div className="truncate font-mono text-[11px] text-muted">{opt.id}</div>}
                  </div>
                  {active && <Check size={14} className="shrink-0 text-accent" />}
                </button>
              );
            })}

            {trimmedQuery && !exactMatchExists && (
              <button
                type="button"
                onClick={() => handleSelect(trimmedQuery)}
                className="flex w-full items-center justify-between gap-2 border-t border-border px-3 py-2 text-left text-[12.5px] text-accent hover:bg-hover cursor-pointer"
              >
                <span className="truncate">
                  Use custom ID: <code className="font-mono font-medium">{trimmedQuery}</code>
                </span>
              </button>
            )}

            {!showDefaultOption && filtered.length === 0 && !trimmedQuery && (
              <div className="px-3 py-3 text-center text-[12.5px] text-muted">No matching models</div>
            )}
          </div>

          {statusHint && (
            <div className="border-t border-border bg-canvas px-3 py-1.5 text-[11.5px] text-muted">
              {statusHint}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
