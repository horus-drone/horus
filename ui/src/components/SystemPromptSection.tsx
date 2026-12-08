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

type PromptKind = "autonomy" | "classic";

interface PromptEditor {
  kind: PromptKind;
  label: string;
  help: string;
}

const PROMPT_EDITORS: PromptEditor[] = [
  {
    kind: "autonomy",
    label: "Autonomous Vision Mode prompt",
    help: "Used when the drone finds and approaches targets itself. This prompt teaches the pilot to lock onto a target and stop at a safe distance.",
  },
  {
    kind: "classic",
    label: "Classic Mode prompt",
    help: "Used when the pilot flies one move at a time under direct control. This prompt teaches careful step-by-step flying and reporting.",
  },
];

export function SystemPromptSection({ token, refreshNonce = 0, onSaved }: Props) {
  const toast = useToast();
  const [state, setState] = useState<SystemPromptState | null>(null);
  const [drafts, setDrafts] = useState<Record<PromptKind, string>>({
    autonomy: "",
    classic: "",
  });
  const [savingKind, setSavingKind] = useState<PromptKind | null>(null);
  const [resettingKind, setResettingKind] = useState<PromptKind | null>(null);

  useEffect(() => {
    horusApi
      .getSystemPrompt(token)
      .then((res) => {
        setState(res);
        setDrafts({
          autonomy: res.effective_autonomy,
          classic: res.effective_classic,
        });
      })
      .catch(() => {});
  }, [token, refreshNonce]);

  const effectiveFor = (kind: PromptKind) =>
    kind === "autonomy" ? state?.effective_autonomy : state?.effective_classic;
  const defaultFor = (kind: PromptKind) =>
    kind === "autonomy" ? state?.default_autonomy : state?.default_classic;
  const isCustomizedFor = (kind: PromptKind) =>
    Boolean(kind === "autonomy" ? state?.custom_autonomy : state?.custom_classic);
  const isDirtyFor = (kind: PromptKind) =>
    Boolean(state && drafts[kind].trim() !== (effectiveFor(kind) ?? "").trim());
  const anyCustomized =
    Boolean(state?.custom_autonomy) || Boolean(state?.custom_classic);

  const handleSave = async (kind: PromptKind) => {
    const value = drafts[kind].trim();
    if (!value) {
      toast.warning("Prompt cannot be empty", "Use Reset to Default to restore built-in guidance.");
      return;
    }
    setSavingKind(kind);
    try {
      const updated = await horusApi.putSystemPrompt(token, kind, value);
      setState(updated);
      setDrafts({
        autonomy: updated.effective_autonomy,
        classic: updated.effective_classic,
      });
      onSaved?.();
      toast.success("System prompt saved", "Applied to new turns immediately.");
    } catch (e: unknown) {
      toast.error("Failed to save prompt", e instanceof Error ? e.message : String(e));
    } finally {
      setSavingKind(null);
    }
  };

  const handleReset = async (kind: PromptKind) => {
    setResettingKind(kind);
    try {
      const updated = await horusApi.putSystemPrompt(token, kind, null);
      setState(updated);
      setDrafts({
        autonomy: updated.effective_autonomy,
        classic: updated.effective_classic,
      });
      onSaved?.();
      toast.info("System prompt reset to default");
    } catch (e: unknown) {
      toast.error("Failed to reset prompt", e instanceof Error ? e.message : String(e));
    } finally {
      setResettingKind(null);
    }
  };

  return (
    <Section
      title="AI Pilot System Prompt"
      description="The standing instructions sent to the AI pilot at the start of every mission. There is one prompt per Flight Control Engine, and both are shown here. Edit either one, then save that prompt; saved edits apply on the very next turn, with no restart needed."
      action={
        <StatusBadge tone={anyCustomized ? "warn" : "neutral"}>
          {anyCustomized ? "Customized" : "Default"}
        </StatusBadge>
      }
    >
      <div className="flex flex-col gap-5 rounded-card border border-border bg-surface p-5">
        {PROMPT_EDITORS.map((editor) => {
          const draft = drafts[editor.kind];
          const defaultText = defaultFor(editor.kind) ?? "";
          const customized = isCustomizedFor(editor.kind);
          return (
            <div
              key={editor.kind}
              className="flex flex-col gap-2.5 border-t border-border pt-4 first:border-t-0 first:pt-0"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-[13.5px] font-medium text-primary">{editor.label}</span>
                <span className="font-mono text-[12px] text-muted">
                  {draft.length} chars (default {defaultText.length})
                </span>
              </div>
              <p className="text-[12.5px] text-secondary">{editor.help}</p>
              <textarea
                rows={12}
                value={draft}
                onChange={(e) =>
                  setDrafts((prev) => ({ ...prev, [editor.kind]: e.target.value }))
                }
                spellCheck={false}
                aria-label={editor.label}
                className="w-full resize-y rounded-control border border-border bg-canvas px-3.5 py-3 font-mono text-[12.5px] leading-relaxed text-primary transition-colors focus:border-accent focus:outline-none"
                placeholder="Loading system prompt..."
              />
              <div className="flex flex-wrap items-center justify-end gap-2">
                <Button
                  size="sm"
                  loading={resettingKind === editor.kind}
                  disabled={savingKind !== null || resettingKind !== null || (!customized && draft.trim() === defaultText.trim())}
                  onClick={() => void handleReset(editor.kind)}
                >
                  <RotateCcw size={13} /> Reset to Default
                </Button>
                <Button
                  size="sm"
                  variant="primary"
                  loading={savingKind === editor.kind}
                  disabled={savingKind !== null || resettingKind !== null || (!isDirtyFor(editor.kind) && customized)}
                  onClick={() => void handleSave(editor.kind)}
                >
                  <Save size={13} /> Save Prompt
                </Button>
              </div>
            </div>
          );
        })}

        <p className="border-t border-border pt-3 text-[12px] text-muted">
          Changes apply immediately to active AI sessions and are kept for future launches.
          Reset restores the built-in wording for that prompt only.
        </p>
      </div>
    </Section>
  );
}
