"""DAM4SAM streaming object tracker built on Hugging Face SAM 2.1 (`Sam2VideoModel`).

Implements distractor-aware two-part rolling memory for moving drone cameras:
- Conditioning frame 0 is pinned.
- RAM (Recent Appearance Memory): bounded rolling slots updated every 5 visible frames
  when object confidence (`object_score_logits`) exceeds threshold.
- DRM (Distractor-Resolving Memory): separate bounded slots updated when SAM 2.1's
  multi-mask decoder shows strong divergence from an alternative mask AND target area
  remains consistent with a short 12-frame recent window (allowing steady approach growth).
- Out-of-view frames (`object_score_logits <= 0` or empty mask) never pollute RAM/DRM.
- Non-retained session caches and intermediate tensors are explicitly pruned every frame
  so GPU VRAM stays flat across arbitrarily long flights.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import logging
from pathlib import Path
import threading
from typing import Any, Literal, Sequence

import cv2
import numpy as np

from horus.accelerator import (
    autocast_context,
    configure_accelerator,
    is_oom_error,
    release_accelerator_memory,
    select_device,
    select_dtype,
)
from horus.autonomy.models import DEFAULT_SAM2_SIZE, resolve_sam2_model_path

logger = logging.getLogger(__name__)


def _logit_to_confidence(logit: float) -> float:
    if logit >= 20.0:
        return 1.0
    if logit <= -20.0:
        return 0.0
    return float(1.0 / (1.0 + np.exp(-float(logit))))


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.count_nonzero(a & b))
    if inter == 0:
        return 0.0
    union = int(np.count_nonzero(a | b))
    return float(inter) / float(union) if union > 0 else 0.0


def _mask_to_bbox_xyxy(mask: np.ndarray) -> tuple[float, float, float, float] | None:
    ys, xs = np.where(mask)
    if xs.size == 0 or ys.size == 0:
        return None
    return (
        float(xs.min()),
        float(ys.min()),
        float(xs.max() + 1),
        float(ys.max() + 1),
    )


def compute_multimask_divergence(
    multimasks_logits: np.ndarray,
    ious: np.ndarray,
) -> float:
    """Measure `[0, 1]` divergence (`1 - IoU`) between the chosen mask and the best competing mask."""
    if multimasks_logits.ndim != 3 or multimasks_logits.shape[0] < 2:
        return 0.0
    best_idx = int(np.argmax(ious)) if ious.size == multimasks_logits.shape[0] else 0
    chosen = multimasks_logits[best_idx] > 0.0
    chosen_area = int(np.count_nonzero(chosen))
    if chosen_area == 0:
        return 0.0

    best_div = 0.0
    for idx in range(multimasks_logits.shape[0]):
        if idx == best_idx:
            continue
        alt = multimasks_logits[idx] > 0.0
        alt_area = int(np.count_nonzero(alt))
        if alt_area < max(4, int(0.10 * chosen_area)):
            continue
        # Only treat an alternative mask as a distractor candidate if it has meaningful IoU score
        if ious.size == multimasks_logits.shape[0] and float(ious[idx]) < 0.25:
            continue
        div = 1.0 - _mask_iou(chosen, alt)
        if div > best_div:
            best_div = div
    return float(max(0.0, min(1.0, best_div)))


@dataclass(slots=True)
class Dam4SamStepResult:
    """Per-frame tracking output emitted by `Dam4SamTracker`."""

    frame_idx: int
    visible: bool
    state: Literal["tracking", "out_of_view"]
    object_score_logit: float
    tracking_score: float
    mask: np.ndarray | None
    bbox_xyxy: tuple[float, float, float, float] | None
    area_frac: float
    ram_slots: int
    drm_slots: int
    alt_mask_divergence: float = 0.0


class Dam4SamMemoryManager:
    """Two-part bounded RAM / DRM memory scheduler for DAM4SAM on moving drone footage."""

    def __init__(
        self,
        *,
        ram_stride: int = 5,
        max_ram_slots: int = 3,
        max_drm_slots: int = 3,
        ram_logit_threshold: float = 0.5,
        drm_logit_threshold: float = 0.5,
        drm_divergence_threshold: float = 0.25,
        area_window_size: int = 12,
        area_ratio_min: float = 0.60,
        area_ratio_max: float = 1.60,
    ) -> None:
        self.ram_stride = max(1, int(ram_stride))
        self.ram_logit_threshold = float(ram_logit_threshold)
        self.drm_logit_threshold = float(drm_logit_threshold)
        self.drm_divergence_threshold = float(drm_divergence_threshold)
        self.area_ratio_min = float(area_ratio_min)
        self.area_ratio_max = float(area_ratio_max)

        self.pinned_cond_frames: set[int] = {0}
        self.ram_frames: deque[int] = deque(maxlen=max(1, int(max_ram_slots)))
        self.drm_frames: deque[int] = deque(maxlen=max(1, int(max_drm_slots)))
        self.recent_visible_areas: deque[float] = deque(maxlen=max(3, min(15, int(area_window_size))))
        self.visible_frame_count = 0

    def reset(self) -> None:
        self.pinned_cond_frames = {0}
        self.ram_frames.clear()
        self.drm_frames.clear()
        self.recent_visible_areas.clear()
        self.visible_frame_count = 0

    def _is_area_stable(self, area_frac: float) -> bool:
        if len(self.recent_visible_areas) < 3:
            return True
        med = float(np.median(np.asarray(self.recent_visible_areas, dtype=np.float32)))
        if med <= 1e-6:
            return True
        ratio = float(area_frac) / med
        return self.area_ratio_min <= ratio <= self.area_ratio_max

    def update(
        self,
        frame_idx: int,
        *,
        visible: bool,
        object_score_logit: float,
        area_frac: float,
        alt_mask_divergence: float,
    ) -> tuple[bool, bool]:
        """Update RAM and DRM decisions for `frame_idx`.

        Returns `(added_ram, added_drm)`. Out-of-view frames never update RAM or DRM.
        """
        if not visible or area_frac <= 0.0 or object_score_logit <= 0.0:
            return False, False

        if frame_idx == 0:
            self.recent_visible_areas.append(float(area_frac))
            return False, False

        self.visible_frame_count += 1
        area_stable = self._is_area_stable(area_frac)
        self.recent_visible_areas.append(float(area_frac))

        added_ram = False
        added_drm = False

        if (self.visible_frame_count % self.ram_stride == 0) and object_score_logit > self.ram_logit_threshold:
            if frame_idx not in self.ram_frames:
                self.ram_frames.append(int(frame_idx))
            added_ram = True

        if (
            alt_mask_divergence >= self.drm_divergence_threshold
            and object_score_logit > self.drm_logit_threshold
            and area_stable
        ):
            if frame_idx not in self.drm_frames:
                self.drm_frames.append(int(frame_idx))
            added_drm = True

        return added_ram, added_drm

    def keep_frame_indices(self) -> set[int]:
        """Return exact frame indices retained in DAM4SAM memory (`{0} | RAM | DRM`)."""
        return set(self.pinned_cond_frames) | set(self.ram_frames) | set(self.drm_frames)


def _prune_output_entry(entry: dict[str, Any]) -> dict[str, Any]:
    """Keep only lightweight memory-attention tensors in retained frame entries."""
    keep_keys = ("maskmem_features", "maskmem_pos_enc", "object_pointer", "object_score_logits")
    return {k: entry[k] for k in keep_keys if k in entry}


class Dam4SamTracker:
    """Streaming single-object SAM 2.1 tracker with DAM4SAM memory & out-of-view auto-recovery."""

    def __init__(
        self,
        *,
        models_dir: Path | str | None = None,
        sam2_size: str = DEFAULT_SAM2_SIZE,
        device: str | None = None,
        out_of_view_logit_threshold: float = 0.0,
        min_mask_area_px: int = 9,
    ) -> None:
        self._models_dir = models_dir
        self._sam2_size = sam2_size
        self._device = str(select_device(device))
        self._oov_logit_thresh = float(out_of_view_logit_threshold)
        self._min_mask_area_px = max(1, int(min_mask_area_px))

        self._lock = threading.RLock()
        self._model: Any | None = None
        self._processor: Any | None = None
        self._session: Any | None = None
        self._dtype: Any | None = None
        self._frame_idx = 0
        self._hook_handle: Any | None = None
        self._last_decoder_capture: dict[str, Any] = {}
        self.memory = Dam4SamMemoryManager()

    @property
    def sam2_size(self) -> str:
        return self._sam2_size

    def load(self) -> None:
        """Load SAM 2.1 model and processor completely offline (`local_files_only=True`)."""
        with self._lock:
            if self._model is not None and self._processor is not None:
                return
            from transformers import Sam2VideoModel, Sam2VideoProcessor

            model_path = resolve_sam2_model_path(self._sam2_size, self._models_dir)
            if not (model_path.is_dir() and (model_path / "config.json").is_file()):
                raise FileNotFoundError(
                    f"SAM 2.1 model `{self._sam2_size}` missing at {model_path}. Run `horus setup`."
                )

            configure_accelerator()
            device = select_device(self._device)
            dtype = select_dtype(device)
            try:
                processor = Sam2VideoProcessor.from_pretrained(str(model_path), local_files_only=True)
                model = Sam2VideoModel.from_pretrained(str(model_path), local_files_only=True)
                model.eval()
                model = model.to(device=device, dtype=dtype)
            except Exception as exc:
                if is_oom_error(exc):
                    logger.error(
                        "SAM 2.1 could not fit on %s; releasing the accelerator cache.",
                        device,
                    )
                    release_accelerator_memory(device)
                raise

            self._device = str(device)
            self._dtype = dtype
            self._processor = processor
            self._model = model
            self._attach_decoder_hook()

    def _attach_decoder_hook(self) -> None:
        if self._hook_handle is not None:
            try:
                self._hook_handle.remove()
            except Exception:
                pass
            self._hook_handle = None
        if self._model is None or not hasattr(self._model, "mask_decoder"):
            return

        def _hook(_mod: Any, _inp: Any, out: Any) -> None:
            try:
                self._last_decoder_capture = {
                    "multimasks": out[0].detach(),
                    "ious": out[1].detach(),
                }
            except Exception:
                self._last_decoder_capture = {}

        self._hook_handle = self._model.mask_decoder.register_forward_hook(_hook)

    def _extract_divergence(self) -> float:
        cap = self._last_decoder_capture
        self._last_decoder_capture = {}
        if not cap or "multimasks" not in cap or "ious" not in cap:
            return 0.0
        mm = cap["multimasks"]
        ious = cap["ious"]
        # Expected shapes: multimasks (1, 1, M, H, W), ious (1, 1, M)
        if mm.ndim < 4 or mm.shape[-3] < 2:
            return 0.0
        if hasattr(mm, "detach") and hasattr(mm, "device"):
            try:
                return self._compute_divergence_torch(mm, ious)
            except Exception:
                logger.debug("Torch multimask divergence failed; falling back to NumPy", exc_info=True)
        mm_np = mm[0, 0].float().cpu().numpy() if mm.ndim == 5 else mm[0].float().cpu().numpy()
        ious_np = ious[0, 0].float().cpu().numpy() if ious.ndim == 3 else ious.reshape(-1).float().cpu().numpy()
        return compute_multimask_divergence(mm_np, ious_np)

    @staticmethod
    def _compute_divergence_torch(multimasks: Any, ious: Any) -> float:
        """Compute mask divergence on the accelerator and return one scalar.

        The previous path copied the full multimask logits to the CPU every frame. Only the
        per-candidate areas and intersections are needed, so those stay on the device.
        """
        import torch

        mm = multimasks[0, 0] if multimasks.ndim == 5 else multimasks[0]
        if mm.ndim != 3 or mm.shape[0] < 2:
            return 0.0
        flat_ious = ious.reshape(-1)
        count = int(mm.shape[0])
        if int(flat_ious.numel()) == count:
            best_idx = int(torch.argmax(flat_ious).item())
        else:
            best_idx = 0
        chosen = mm[best_idx] > 0.0
        chosen_area = int(chosen.sum().item())
        if chosen_area == 0:
            return 0.0
        best_div = 0.0
        min_alt_area = max(4, int(0.10 * chosen_area))
        for idx in range(count):
            if idx == best_idx:
                continue
            alt = mm[idx] > 0.0
            alt_area = int(alt.sum().item())
            if alt_area < min_alt_area:
                continue
            if int(flat_ious.numel()) == count and float(flat_ious[idx].item()) < 0.25:
                continue
            intersection = int((chosen & alt).sum().item())
            union = chosen_area + alt_area - intersection
            divergence = 1.0 - (float(intersection) / float(union)) if union > 0 else 0.0
            if divergence > best_div:
                best_div = divergence
        return float(max(0.0, min(1.0, best_div)))

    def _prune_session(
        self,
        frame_idx: int,
        *,
        visible: bool,
        added_ram: bool,
        added_drm: bool,
    ) -> None:
        """Enforce DAM4SAM memory slots and prune stale tensors so CUDA VRAM stays flat."""
        sess = self._session
        if sess is None:
            return

        # 1. Remove raw frame tensors from session dictionary immediately after forward pass
        if getattr(sess, "processed_frames", None) is not None:
            sess.processed_frames.clear()

        obj_idx = 0
        out_dict = sess.output_dict_per_obj.get(obj_idx)
        if out_dict is None:
            return

        cond_map = out_dict.setdefault("cond_frame_outputs", {})
        non_cond_map = out_dict.setdefault("non_cond_frame_outputs", {})
        tracked_map = sess.frames_tracked_per_obj.get(obj_idx, {})

        # 2. Never admit occluded/out-of-view frames into memory
        if not visible:
            non_cond_map.pop(frame_idx, None)
            tracked_map.pop(frame_idx, None)
        else:
            # Promote newly chosen RAM or DRM frame into conditioning memory so
            # Sam2VideoModel memory attention attends to {0} | RAM | DRM regardless of gap size.
            if (added_ram or added_drm) and frame_idx in non_cond_map:
                cond_map[frame_idx] = _prune_output_entry(non_cond_map[frame_idx])
            elif frame_idx == 0 and 0 in cond_map:
                cond_map[0] = _prune_output_entry(cond_map[0])

        # 3. Prune conditioning memory strictly to pinned frame 0 + active RAM + DRM slots
        keep_cond = self.memory.keep_frame_indices()
        for k in list(cond_map.keys()):
            if k not in keep_cond:
                cond_map.pop(k, None)

        # 4. Keep at most the most recent visible frame in non_cond_frame_outputs for local continuity
        latest_non_cond = {frame_idx} if (visible and frame_idx > 0) else set()
        for k in list(non_cond_map.keys()):
            if k not in latest_non_cond:
                non_cond_map.pop(k, None)
            else:
                non_cond_map[k] = _prune_output_entry(non_cond_map[k])

        keep_tracked = keep_cond | latest_non_cond
        for k in list(tracked_map.keys()):
            if k not in keep_tracked:
                tracked_map.pop(k, None)

    def _run_step(
        self,
        bgr_frame: np.ndarray,
        frame_idx: int,
        *,
        is_init: bool = False,
        point_norm: tuple[float, float] | None = None,
        bbox_norm: tuple[float, float, float, float] | None = None,
    ) -> Dam4SamStepResult:
        import torch
        import torch.nn.functional as F

        assert self._model is not None and self._processor is not None and self._session is not None
        h, w = bgr_frame.shape[:2]
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        inputs = self._processor(images=rgb, return_tensors="pt")
        pixel_frame = inputs.pixel_values[0].to(device=self._device, dtype=self._dtype)

        if is_init:
            prompt_kwargs: dict[str, Any] = {
                "inference_session": self._session,
                "frame_idx": 0,
                "obj_ids": 1,
                "original_size": (int(h), int(w)),
            }
            if bbox_norm is not None:
                x1n, y1n, x2n, y2n = (max(0.0, min(1.0, float(v))) for v in bbox_norm)
                bx1 = max(0.0, min(float(w - 2), x1n * w))
                by1 = max(0.0, min(float(h - 2), y1n * h))
                bx2 = max(bx1 + 2.0, min(float(w), x2n * w))
                by2 = max(by1 + 2.0, min(float(h), y2n * h))
                prompt_kwargs["input_boxes"] = [[[bx1, by1, bx2, by2]]]
            elif point_norm is not None:
                px = max(0.0, min(float(w - 1), float(point_norm[0]) * w))
                py = max(0.0, min(float(h - 1), float(point_norm[1]) * h))
                prompt_kwargs["input_points"] = [[[[px, py]]]]
                prompt_kwargs["input_labels"] = [[[1]]]
            else:
                raise ValueError("Provide `point_norm` or `bbox_norm` to initialize DAM4SAM")
            self._processor.add_inputs_to_inference_session(**prompt_kwargs)

        self._last_decoder_capture = {}
        try:
            with torch.inference_mode(), autocast_context(self._device, self._dtype):
                out = self._model(
                    inference_session=self._session,
                    frame=pixel_frame,
                    frame_idx=frame_idx,
                )
                mask_tensor = F.interpolate(
                    out.pred_masks.float(),
                    size=(int(h), int(w)),
                    mode="bilinear",
                    align_corners=False,
                )[0, 0] > 0.0
        except Exception as exc:
            if is_oom_error(exc):
                logger.error(
                    "SAM 2.1 ran out of memory on %s; releasing the accelerator cache.",
                    self._device,
                )
                release_accelerator_memory(self._device)
            raise

        obj_logit = float(out.object_score_logits.reshape(-1)[0].item()) if out.object_score_logits is not None else 0.0
        divergence = self._extract_divergence()

        mask_np = mask_tensor.detach().cpu().numpy().astype(bool)
        area_px = int(np.count_nonzero(mask_np))
        visible = (obj_logit > self._oov_logit_thresh) and (area_px >= self._min_mask_area_px)
        area_frac = float(area_px) / max(1.0, float(h * w)) if visible else 0.0
        bbox_xyxy = _mask_to_bbox_xyxy(mask_np) if visible else None
        if bbox_xyxy is None:
            visible = False
            area_frac = 0.0

        added_ram, added_drm = self.memory.update(
            frame_idx,
            visible=visible,
            object_score_logit=obj_logit,
            area_frac=area_frac,
            alt_mask_divergence=divergence,
        )
        self._prune_session(
            frame_idx,
            visible=visible,
            added_ram=added_ram,
            added_drm=added_drm,
        )

        return Dam4SamStepResult(
            frame_idx=frame_idx,
            visible=visible,
            state="tracking" if visible else "out_of_view",
            object_score_logit=obj_logit,
            tracking_score=_logit_to_confidence(obj_logit) if visible else 0.0,
            mask=mask_np if visible else None,
            bbox_xyxy=bbox_xyxy,
            area_frac=area_frac,
            ram_slots=len(self.memory.ram_frames),
            drm_slots=len(self.memory.drm_frames),
            alt_mask_divergence=divergence,
        )

    def init_track(
        self,
        bgr_frame: np.ndarray,
        *,
        point_norm: tuple[float, float] | None = None,
        bbox_norm: tuple[float, float, float, float] | None = None,
    ) -> Dam4SamStepResult:
        """Start a fresh SAM 2.1 streaming session on `bgr_frame` at frame 0."""
        with self._lock:
            self.load()
            self.reset()
            self._session = self._processor.init_video_session(
                inference_device=self._device,
                inference_state_device=self._device,
                video_storage_device=self._device,
                max_vision_features_cache_size=1,
                dtype=self._dtype,
            )
            self._frame_idx = 0
            return self._run_step(
                bgr_frame,
                0,
                is_init=True,
                point_norm=point_norm,
                bbox_norm=bbox_norm,
            )

    def track_frame(self, bgr_frame: np.ndarray) -> Dam4SamStepResult:
        """Track the locked object on the next incoming frame."""
        with self._lock:
            if self._session is None or self._model is None or self._processor is None:
                raise RuntimeError("Dam4SamTracker session is not initialized")
            self._frame_idx += 1
            return self._run_step(bgr_frame, self._frame_idx, is_init=False)

    def reset(self) -> None:
        with self._lock:
            if self._session is not None:
                try:
                    self._session.reset_inference_session()
                except Exception:
                    pass
                self._session = None
            self._frame_idx = 0
            self._last_decoder_capture = {}
            self.memory.reset()

    def unload(self) -> None:
        with self._lock:
            self.reset()
            if self._hook_handle is not None:
                try:
                    self._hook_handle.remove()
                except Exception:
                    pass
                self._hook_handle = None
            self._model = None
            self._processor = None
            self._dtype = None
            release_accelerator_memory(self._device)
