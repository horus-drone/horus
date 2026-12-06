import { RotateCcw, Save } from "lucide-react";
import { useEffect, useState } from "react";
import { horusApi } from "../api";
import type { SystemPromptState } from "../types";
import { Button } from "./common/Button";
import { Section, StatusBadge } from "./common/Surface";
import { useToast } from "./common/Toast";

interface Props {
  token: string;
  refreshNonce?: number;
  onSaved?: () => void;
}

type PromptTab = "autonomy" | "classic";

export function SystemPromptSection({ token, refreshNonce = 0, onSaved }: Props) {
  const toast = useToast();
  const [state, setState] = useState<SystemPromptState | null>(null);
  const [tab, setTab] = useState<PromptTab>("autonomy");
  const [draft, setDraft] = useState("");
  const [saving, setSaving] = useState(false);
  const [resetting, setResetting] = useState(false);

  const loadPrompts = () => {
    horusApi
      .getSystemPrompt(token)
      .then((res) => {
        setState(res);
        setDraft(tab === "autonomy" ? res.effective_autonomy : res.effective_classic);
      })
      .catch(() => {});
  };

  useEffect(() => {
    horusApi
      .getSystemPrompt(token)
      .then((res) => {
        setState(res);
        const initialTab: PromptTab =
          res.active_control_system === "classic" ? "classic" : "autonomy";
        setTab(initialTab);
        setDraft(
          initialTab === "autonomy" ? res.effective_autonomy : res.effective_classic,
        );
      })
      .catch(() => {});
  }, [token, refreshNonce]);

  const handleSelectTab = (next: PromptTab) => {
    setTab(next);
    if (state) {
      setDraft(next === "autonomy" ? state.effective_autonomy : state.effective_classic);
    }
  };

  const isCustomized = Boolean(
    state && (tab === "autonomy" ? state.custom_autonomy : state.custom_classic),
  );
  const defaultText = state
    ? tab === "autonomy"
      ? state.default_autonomy
      : state.default_classic
    : "";
  const isDirty = state
    ? draft.trim() !==
      (tab === "autonomy" ? state.effective_autonomy : state.effective_classic).trim()
    : false;

  const handleSave = async () => {
    if (!draft.trim()) {
      toast.warning("Prompt cannot be empty", "Use Reset to Default to restore built-in guidance.");
      return;
    }
    setSaving(true);
    try {
      const updated = await horusApi.putSystemPrompt(token, tab, draft.trim());
      setState(updated);
      setDraft(tab === "autonomy" ? updated.effective_autonomy : updated.effective_classic);
      onSaved?.();
      toast.success("System prompt saved", "Applied to new turns immediately.");
    } catch (e: unknown) {
      toast.error("Failed to save prompt", e instanceof Error ? e.message : String(e));
    } finally {
      setSaving(false);
    }
  };

  const handleReset = async () => {
    setResetting(true);
    try {
      const updated = await horusApi.putSystemPrompt(token, tab, null);
      setState(updated);
      setDraft(tab === "autonomy" ? updated.effective_autonomy : updated.effective_classic);
      onSaved?.();
      toast.info("System prompt reset to default");
    } catch (e: unknown) {
      toast.error("Failed to reset prompt", e instanceof Error ? e.message : String(e));
    } finally {
      setResetting(false);
    }
  };

  return (
    <Section
      title="AI Pilot System Prompt"
      description="Inspect and customize the mission instructions sent to the AI Pilot for each Flight Control Engine. Saved edits apply on the very next turn without restarting."
      action={
        <StatusBadge tone={isCustomized ? "warn" : "neutral"}>
          {isCustomized ? "Customized" : "Default"}
        </StatusBadge>
      }
    >
      <div className="flex flex-col gap-4 rounded-[10px] border border-border bg-surface p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="inline-flex rounded-[8px] border border-border bg-canvas p-1">
            <button
              type="button"
              onClick={() => handleSelectTab("autonomy")}
              className={`rounded-[6px] px-3 py-1.5 text-[12.5px] font-medium transition-colors cursor-pointer ${
                tab === "autonomy"
                  ? "bg-accent text-on-accent shadow-xs"
                  : "text-secondary hover:text-primary"
              }`}
            >
              Autonomous Vision Mode
            </button>
            <button
              type="button"
              onClick={() => handleSelectTab("classic")}
              className={`rounded-[6px] px-3 py-1.5 text-[12.5px] font-medium transition-colors cursor-pointer ${
                tab === "classic"
                  ? "bg-accent text-on-accent shadow-xs"
                  : "text-secondary hover:text-primary"
              }`}
            >
              Classic Mode
            </button>
          </div>
          <span className="font-mono text-[12px] text-muted">
            {draft.length} chars (default {defaultText.length})
          </span>
        </div>

        <textarea
          rows={9}
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          spellCheck={false}
          className="w-full resize-y rounded-[8px] border border-border bg-canvas px-3.5 py-3 font-mono text-[12.5px] leading-relaxed text-primary outline-none transition-colors focus:border-accent"
          placeholder="Loading system prompt..."
        />

        <div className="flex flex-wrap items-center justify-between gap-3">
          <span className="text-[12px] text-muted">
            Changes apply immediately to active API sessions and are persisted for future launches.
          </span>
          <div className="flex flex-wrap items-center gap-2">
            <Button
              size="sm"
              loading={resetting}
              disabled={!isCustomized && draft.trim() === defaultText.trim()}
              onClick={() => void handleReset()}
            >
              <RotateCcw size={13} /> Reset to Default
            </Button>
            <Button
              size="sm"
              variant="primary"
              loading={saving}
              disabled={!isDirty && isCustomized}
              onClick={() => void handleSave()}
            >
              <Save size={13} /> Save Prompt
            </Button>
          </div>
        </div>
      </div>
    </Section>
  );
}
