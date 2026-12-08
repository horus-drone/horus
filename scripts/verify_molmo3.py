#!/usr/bin/env python3
"""Standalone verification script for Imaginare/Molmo3-4B-bnb-4bit inside HORUS.

Tests image and video modes in isolation, verifying every grounding head
(points, segmentation, points_3d, bounding_boxes_3d + camera_intrinsics,
video_points, video_tracks) across configurable max_crops and video FPS settings.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from horus.autonomy.molmo3_engine import LiveVideoBuffer, Molmo3Engine


def _make_synthetic_image(width: int = 640, height: int = 480) -> np.ndarray:
    """Create a synthetic outdoor-like BGR scene with a distinct red vehicle/crate & person silhouette."""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    # Sky & ground split
    img[: height // 2, :] = (210, 165, 110)  # BGR sky blue
    img[height // 2 :, :] = (70, 115, 75)     # BGR grass green
    # Grey road strip
    cv2.rectangle(img, (0, int(height * 0.62)), (width, int(height * 0.88)), (95, 95, 100), -1)
    # Distinct bright red car/box on left-center
    cv2.rectangle(img, (150, 260), (290, 350), (35, 35, 220), -1)
    cv2.rectangle(img, (175, 225), (265, 260), (45, 45, 235), -1)
    cv2.circle(img, (180, 352), 18, (25, 25, 25), -1)
    cv2.circle(img, (260, 352), 18, (25, 25, 25), -1)
    # Yellow backpack / cone on right
    pts = np.array([[470, 280], [445, 370], [495, 370]], dtype=np.int32)
    cv2.fillPoly(img, [pts], (30, 220, 240))
    return img


def _populate_synthetic_video_buffer(fps_source: float = 4.0, duration_s: float = 4.0) -> LiveVideoBuffer:
    """Create a synthetic rolling video buffer with a red ball moving left -> right."""
    buf = LiveVideoBuffer(max_duration_s=15.0, ingest_fps=fps_source)
    n_frames = max(4, int(round(fps_source * duration_s)))
    w, h = 640, 480
    t0 = 1000.0
    for i in range(n_frames):
        frac = float(i) / float(max(1, n_frames - 1))
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        frame[: h // 2, :] = (195, 155, 105)
        frame[h // 2 :, :] = (80, 105, 80)
        cx = int(round(100 + frac * 440))
        cy = 310
        cv2.circle(frame, (cx, cy), 34, (30, 35, 230), -1)
        buf.push_frame(i + 1, t0 + (float(i) / fps_source), frame)
    return buf


def _summarize_elements(elements: list[dict[str, Any]]) -> dict[str, Any]:
    counts: dict[str, int] = {}
    sample: list[dict[str, Any]] = []
    for el in elements:
        t = str(el.get("type") or "unknown")
        counts[t] = counts.get(t, 0) + 1
        entry: dict[str, Any] = {
            "type": t,
            "confidence": el.get("confidence"),
            "n_coords": len(el.get("coordinates") or []),
            "n_masks": len(el.get("masks") or []),
        }
        if el.get("coordinates"):
            entry["first_coord"] = el["coordinates"][0]
        if el.get("masks"):
            m0 = el["masks"][0]
            entry["first_mask"] = {k: m0.get(k) for k in ("width", "height", "pixel_count", "area_frac", "bbox_norm")}
        sample.append(entry)
    return {"counts": counts, "sample": sample}


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Molmo3-4B-bnb-4bit image & video grounding heads.")
    parser.add_argument("--image", type=str, default=None, help="Optional path to test image")
    parser.add_argument("--video", type=str, default=None, help="Optional path to test video")
    parser.add_argument("--crops", type=str, default="4,8", help="Comma-separated max_crops values to benchmark (default: 4,8)")
    parser.add_argument("--fps", type=str, default="0.5,1.0,2.0", help="Comma-separated video FPS values to benchmark (default: 0.5,1.0,2.0)")
    parser.add_argument("--max-frames", type=int, default=6, help="Max frames per video clip (default: 6)")
    parser.add_argument("--precision", type=str, default="auto", choices=("auto", "bf16", "fp16", "fp32"))
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--json", action="store_true", help="Print JSON summary")
    args = parser.parse_args()

    crops_list = [int(x.strip()) for x in args.crops.split(",") if x.strip()]
    fps_list = [float(x.strip()) for x in args.fps.split(",") if x.strip()]

    engine = Molmo3Engine(device=args.device, precision=args.precision)
    print(f"[molmo3] Loading {engine.repo_id}...")
    st = engine.load()
    print(f"[molmo3] Loaded in {st['load_time_ms']} ms | runtime={st['runtime']} | vram={st['vram']}")

    image_input: Any = args.image if args.image else _make_synthetic_image()
    report: dict[str, Any] = {
        "load": {
            "load_time_ms": st["load_time_ms"],
            "runtime": st["runtime"],
            "vram": st["vram"],
        },
        "image_tests": [],
        "video_tests": [],
    }

    image_cases = [
        ("qa", "Describe what you see in this scene in one sentence.", 128),
        ("points", "Point to the red car.", 256),
        ("segmentation", "Segment the red car.", 256),
        ("points_3d", "Point to the red car and tell me how far it is from the camera.", 256),
        ("boxes_3d", "Find the 3D boxes for car.", 256),
    ]

    for crops in crops_list:
        for case_name, prompt, max_tok in image_cases:
            t0 = time.perf_counter()
            res = engine.query_image(image_input, prompt, max_new_tokens=max_tok, max_crops=crops)
            wall_ms = int(round((time.perf_counter() - t0) * 1000.0))
            summary = _summarize_elements(res["elements"])
            rec = {
                "case": case_name,
                "max_crops": crops,
                "latency_ms": res["latency_ms"],
                "wall_ms": wall_ms,
                "peak_vram_mb": res["vram"].get("peak_mb"),
                "allocated_vram_mb": res["vram"].get("allocated_mb"),
                "text": res["text"],
                **summary,
            }
            report["image_tests"].append(rec)
            print(
                f"[image crops={crops} {case_name}] {res['latency_ms']} ms | "
                f"peak_vram={res['vram'].get('peak_mb')} MB | counts={summary['counts']} | text={res['text']!r}"
            )

    buf = _populate_synthetic_video_buffer() if not args.video else None
    video_cases = [
        ("video_qa", "Describe what happens in this video in one sentence.", 128),
        ("video_points", "Point to the red ball across the video.", 256),
        ("video_tracks", "Track the red ball through the video.", 384),
    ]

    for fps in fps_list:
        for case_name, prompt, max_tok in video_cases:
            src: Any = args.video if args.video else buf.sample_clip(fps=fps, duration_s=4.0, max_frames=args.max_frames)
            res = engine.query_video(src, prompt, fps=fps, max_frames=args.max_frames, max_new_tokens=max_tok)
            summary = _summarize_elements(res["elements"])
            rec = {
                "case": case_name,
                "requested_fps": fps,
                "effective_fps": res.get("effective_fps"),
                "frame_count": res.get("frame_count"),
                "latency_ms": res["latency_ms"],
                "peak_vram_mb": res["vram"].get("peak_mb"),
                "allocated_vram_mb": res["vram"].get("allocated_mb"),
                "text": res["text"],
                **summary,
            }
            report["video_tests"].append(rec)
            print(
                f"[video fps={fps} n={res.get('frame_count')} {case_name}] {res['latency_ms']} ms | "
                f"peak_vram={res['vram'].get('peak_mb')} MB | counts={summary['counts']} | text={res['text']!r}"
            )

    engine.unload()
    if args.json:
        print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
