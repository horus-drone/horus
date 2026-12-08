import clsx from 'clsx';
import { ChevronLeft, ChevronRight, ExternalLink, Minus, Plus, RotateCcw, X } from 'lucide-react';
import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react';

// Ported from UVDB's MediaLightbox (components/common/MediaLightbox.tsx), adapted
// for HORUS Studio: pictures are session blob URLs fetched from the AI view store,
// so blob: and data: URLs pass through instead of only http(s) media URLs.
export interface MediaLightboxItem {
  url: string;
  label?: string;
  kind?: 'image' | 'backdrop' | 'sprite' | 'card';
}

export interface MediaLightboxProps {
  items: readonly MediaLightboxItem[];
  activeIndex: number | null;
  onIndexChange: (index: number | null) => void;
  fallbackTitle?: string;
}

function normalizeImageUrl(url: string | null | undefined): string | null {
  if (!url) return null;
  const trimmed = url.trim();
  if (!trimmed) return null;
  if (
    trimmed.startsWith('/') ||
    trimmed.startsWith('blob:') ||
    /^data:image\//i.test(trimmed)
  ) {
    return trimmed;
  }
  try {
    const parsed = new URL(trimmed);
    return parsed.protocol === 'https:' || parsed.protocol === 'http:' ? trimmed : null;
  } catch {
    return null;
  }
}

function sanitizeExternalUrl(rawUrl: string | null | undefined): string | null {
  if (!rawUrl) return null;
  const trimmed = rawUrl.trim();
  try {
    const parsed = new URL(trimmed);
    if (parsed.protocol === 'https:' || parsed.protocol === 'http:') {
      return trimmed;
    }
  } catch {
    // Reject malformed, relative and blob URLs for the external "open original" link.
  }
  return null;
}

const MIN_SCALE = 1;
const MAX_SCALE = 5;
const SLIGHT_ZOOM_SWIPE_SCALE = 1.15;
const DOUBLE_TAP_ZOOM = 2.4;
const EXIT_DURATION_MS = 200;
const DISMISS_DRAG_Y_PX = 95;
const DISMISS_VELOCITY_PX_MS = 0.45;

function prefersReducedMotion(): boolean {
  return (
    typeof window !== 'undefined' &&
    Boolean(window.matchMedia?.('(prefers-reduced-motion: reduce)').matches)
  );
}

interface ViewTransform {
  scale: number;
  x: number;
  y: number;
  swipeX: number;
  dismissY: number;
}

/**
 * High-performance media lightbox with GPU-composited gestures for mobile and desktop:
 * - Zero React re-renders during drag-to-dismiss, horizontal swipe, pan, pinch, or zoom interpolation
 * - 1:1 touch tracking with flick velocity detection and seamless off-screen dismiss exit
 * - Prevents browser double-tap zoom and Safari/trackpad pinch-zoom overlap
 */
export function MediaLightbox({
  items,
  activeIndex,
  onIndexChange,
  fallbackTitle = 'Media',
}: MediaLightboxProps) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const stageRef = useRef<HTMLDivElement | null>(null);
  const backdropRef = useRef<HTMLDivElement | null>(null);
  const dismissWrapRef = useRef<HTMLDivElement | null>(null);
  const trackRef = useRef<HTMLDivElement | null>(null);
  const chromeTopRef = useRef<HTMLDivElement | null>(null);
  const chromeNavRef = useRef<HTMLDivElement | null>(null);
  const chromeBottomRef = useRef<HTMLDivElement | null>(null);
  const zoomLabelRef = useRef<HTMLSpanElement | null>(null);
  const imgRefs = useRef<Array<HTMLImageElement | null>>([]);
  const thumbRefs = useRef<Array<HTMLButtonElement | null>>([]);

  const [stageEl, setStageEl] = useState<HTMLDivElement | null>(null);
  const setStageNode = useCallback((node: HTMLDivElement | null) => {
    stageRef.current = node;
    setStageEl(node);
  }, []);

  const isOpen = activeIndex !== null && activeIndex >= 0 && activeIndex < items.length;
  const [rendered, setRendered] = useState(isOpen);
  const shouldRender = isOpen || rendered;
  const [lastValidIndex, setLastValidIndex] = useState(0);
  const [zoomPct, setZoomPct] = useState(100);
  const [cursorMode, setCursorMode] = useState<'zoom-in' | 'grab' | 'grabbing'>('zoom-in');

  const safeIndex = isOpen ? activeIndex : Math.min(lastValidIndex, Math.max(0, items.length - 1));
  const safeIndexRef = useRef(safeIndex);
  safeIndexRef.current = safeIndex;
  const itemsCountRef = useRef(items.length);
  itemsCountRef.current = items.length;
  const activeMedia = shouldRender && items.length > 0 ? items[safeIndex] ?? null : null;

  // Mutable compositor state (never triggers React renders on pointermove)
  const viewRef = useRef<ViewTransform>({ scale: 1, x: 0, y: 0, swipeX: 0, dismissY: 0 });
  const targetRef = useRef<{ scale: number; x: number; y: number }>({ scale: 1, x: 0, y: 0 });
  const rafIdRef = useRef<number | null>(null);
  const closeTimerRef = useRef<number | null>(null);
  const closingRef = useRef(false);
  const prevTrackOpenRef = useRef(false);
  const prevMultiSlideRef = useRef(items.length > 1);
  const dialogEnteredRef = useRef(false);
  const wrapDirectionRef = useRef<'next' | 'prev' | null>(null);
  const pendingWrapRef = useRef<{ cleanup: () => void; snap: () => void } | null>(null);
  const activePointersRef = useRef<Map<number, { x: number; y: number }>>(new Map());
  const lastTouchEndRef = useRef(0);
  const lastTouchPointerUpRef = useRef(0);
  const lastTapRef = useRef<{ time: number; x: number; y: number } | null>(null);

  const pinchRef = useRef<{
    active: boolean;
    initialDist: number;
    initialScale: number;
    initialX: number;
    initialY: number;
    initialMidX: number;
    initialMidY: number;
  } | null>(null);

  const dragRef = useRef<{
    active: boolean;
    mode: 'pan' | 'gesture';
    axis: 'none' | 'x' | 'y';
    pointerId: number;
    startX: number;
    startY: number;
    originX: number;
    originY: number;
    startedAt: number;
    moved: boolean;
    captured: boolean;
    samples: Array<{ x: number; y: number; t: number }>;
  }>({
    active: false,
    mode: 'gesture',
    axis: 'none',
    pointerId: -1,
    startX: 0,
    startY: 0,
    originX: 0,
    originY: 0,
    startedAt: 0,
    moved: false,
    captured: false,
    samples: [],
  });

  const stopAnimation = useCallback(() => {
    if (rafIdRef.current !== null) {
      window.cancelAnimationFrame(rafIdRef.current);
      rafIdRef.current = null;
    }
  }, []);

  const clearCloseTimer = useCallback(() => {
    if (closeTimerRef.current !== null) {
      window.clearTimeout(closeTimerRef.current);
      closeTimerRef.current = null;
    }
  }, []);

  const syncZoomUi = useCallback((scaleVal: number) => {
    const pct = Math.round(scaleVal * 100);
    if (zoomLabelRef.current) {
      zoomLabelRef.current.textContent = `${pct}%`;
    }
    setZoomPct((prev) => (prev === pct ? prev : pct));
    setCursorMode((prev) => {
      if (prev === 'grabbing') return prev;
      const next = scaleVal > 1.01 ? 'grab' : 'zoom-in';
      return prev === next ? prev : next;
    });
  }, []);

  const cancelPendingWrap = useCallback((snapToReal = false) => {
    const pending = pendingWrapRef.current;
    if (!pending) return;
    pendingWrapRef.current = null;
    pending.cleanup();
    if (snapToReal) {
      pending.snap();
    }
  }, []);

  /** Directly writes GPU-composited transforms and opacity to DOM refs without React re-renders. */
  const applyDom = useCallback(
    (opts?: { animateDismiss?: boolean; animateTrack?: boolean; trackSlotOverride?: number }) => {
      const v = viewRef.current;
      const idx = safeIndexRef.current;
      const count = itemsCountRef.current;
      const reduced = prefersReducedMotion();

      const progress = Math.min(1, Math.max(0, v.dismissY / 340));
      const dismissScale = Math.max(0.76, 1 - progress * 0.18);
      const backdropOpacity = Math.max(0.06, 1 - progress * 0.88);
      const chromeOpacity = Math.max(0, 1 - progress * 2.4);

      const backdrop = backdropRef.current;
      if (backdrop) {
        backdrop.style.transition =
          opts?.animateDismiss && !reduced ? 'opacity 240ms ease-out' : 'none';
        backdrop.style.opacity = backdropOpacity.toFixed(3);
      }

      const dismissWrap = dismissWrapRef.current;
      if (dismissWrap) {
        dismissWrap.style.transition =
          opts?.animateDismiss && !reduced
            ? 'transform 280ms cubic-bezier(0.22, 1, 0.36, 1)'
            : 'none';
        dismissWrap.style.transform = `translate3d(0, ${v.dismissY}px, 0) scale(${dismissScale.toFixed(4)})`;
      }

      const chromeTransition =
        opts?.animateDismiss && !reduced ? 'opacity 200ms ease-out' : 'none';
      for (const el of [chromeTopRef.current, chromeNavRef.current, chromeBottomRef.current]) {
        if (!el) continue;
        el.style.transition = chromeTransition;
        el.style.opacity = chromeOpacity.toFixed(3);
      }

      const track = trackRef.current;
      if (track) {
        const slot = opts?.trackSlotOverride ?? (count > 1 ? idx + 1 : 0);
        track.style.transition =
          opts?.animateTrack && !reduced
            ? 'transform 300ms cubic-bezier(0.22, 1, 0.36, 1)'
            : 'none';
        track.style.transform = `translate3d(calc(${-slot * 100}% + ${v.swipeX}px), 0, 0)`;
      }

      const img = imgRefs.current[idx];
      if (img) {
        img.style.transform = `translate3d(${v.x}px, ${v.y}px, 0) scale(${v.scale})`;
      }

      if (zoomLabelRef.current) {
        zoomLabelRef.current.textContent = `${Math.round(v.scale * 100)}%`;
      }
    },
    [],
  );

  const computePanBounds = useCallback((nextScale: number) => {
    if (nextScale <= 1.01) return { maxX: 0, maxY: 0 };
    const stage = stageRef.current;
    const img = imgRefs.current[safeIndexRef.current];
    const stageW = stage?.clientWidth || 800;
    const stageH = stage?.clientHeight || 600;
    const baseW = img?.offsetWidth || stageW;
    const baseH = img?.offsetHeight || stageH;

    return {
      maxX: Math.max(0, (baseW * nextScale - stageW) / 2),
      maxY: Math.max(0, (baseH * nextScale - stageH) / 2),
    };
  }, []);

  const clampPan = useCallback(
    (nextX: number, nextY: number, nextScale: number) => {
      if (nextScale <= 1.01) return { x: 0, y: 0 };
      const { maxX, maxY } = computePanBounds(nextScale);
      return {
        x: Math.max(-maxX, Math.min(maxX, nextX)),
        y: Math.max(-maxY, Math.min(maxY, nextY)),
      };
    },
    [computePanBounds],
  );

  const stepAnimation = useCallback(() => {
    const v = viewRef.current;
    const tgt = targetRef.current;
    const lerp = 0.28;

    const nextScale = v.scale + (tgt.scale - v.scale) * lerp;
    const nextX = v.x + (tgt.x - v.x) * lerp;
    const nextY = v.y + (tgt.y - v.y) * lerp;

    const done =
      Math.abs(tgt.scale - nextScale) < 0.002 &&
      Math.abs(tgt.x - nextX) < 0.35 &&
      Math.abs(tgt.y - nextY) < 0.35;

    if (done) {
      rafIdRef.current = null;
      v.scale = tgt.scale;
      v.x = tgt.x;
      v.y = tgt.y;
      applyDom();
      syncZoomUi(tgt.scale);
      return;
    }

    v.scale = nextScale;
    v.x = nextX;
    v.y = nextY;
    applyDom();
    rafIdRef.current = window.requestAnimationFrame(stepAnimation);
  }, [applyDom, syncZoomUi]);

  const resetTransform = useCallback(
    (animate = false) => {
      targetRef.current = { scale: 1, x: 0, y: 0 };
      viewRef.current.swipeX = 0;
      viewRef.current.dismissY = 0;

      if (!animate || import.meta.env.MODE === 'test' || prefersReducedMotion()) {
        stopAnimation();
        viewRef.current.scale = 1;
        viewRef.current.x = 0;
        viewRef.current.y = 0;
        applyDom({ animateDismiss: false, animateTrack: animate });
        syncZoomUi(1);
        return;
      }

      if (rafIdRef.current === null) {
        rafIdRef.current = window.requestAnimationFrame(stepAnimation);
      }
      applyDom({ animateDismiss: true, animateTrack: true });
      syncZoomUi(1);
    },
    [applyDom, stepAnimation, stopAnimation, syncZoomUi],
  );

  const applyZoomAtPoint = useCallback(
    (nextScaleRaw: number, clientX?: number, clientY?: number, smooth = true) => {
      const baseScale = smooth ? targetRef.current.scale : viewRef.current.scale;
      const baseX = smooth ? targetRef.current.x : viewRef.current.x;
      const baseY = smooth ? targetRef.current.y : viewRef.current.y;
      const clamped = Math.max(MIN_SCALE, Math.min(MAX_SCALE, Number(nextScaleRaw.toFixed(3))));
      const finalScale = clamped <= 1.04 ? 1 : clamped;

      let nextPan = { x: 0, y: 0 };
      if (finalScale > 1.01) {
        const stage = stageRef.current;
        const ratio = finalScale / baseScale;
        if (stage && clientX !== undefined && clientY !== undefined) {
          const rect = stage.getBoundingClientRect();
          const cx = clientX - (rect.left + rect.width / 2);
          const cy = clientY - (rect.top + rect.height / 2);
          nextPan = clampPan(
            cx - ratio * (cx - baseX),
            cy - ratio * (cy - baseY),
            finalScale,
          );
        } else {
          nextPan = clampPan(baseX * ratio, baseY * ratio, finalScale);
        }
      }

      targetRef.current = { scale: finalScale, x: nextPan.x, y: nextPan.y };

      if (!smooth || import.meta.env.MODE === 'test' || prefersReducedMotion()) {
        stopAnimation();
        viewRef.current.scale = finalScale;
        viewRef.current.x = nextPan.x;
        viewRef.current.y = nextPan.y;
        applyDom();
        syncZoomUi(finalScale);
      } else {
        syncZoomUi(finalScale);
        if (rafIdRef.current === null) {
          rafIdRef.current = window.requestAnimationFrame(stepAnimation);
        }
      }
    },
    [applyDom, clampPan, stepAnimation, stopAnimation, syncZoomUi],
  );

  const toggleDoubleZoom = useCallback(
    (clientX: number, clientY: number) => {
      if (targetRef.current.scale > 1.08) {
        resetTransform(true);
      } else {
        applyZoomAtPoint(DOUBLE_TAP_ZOOM, clientX, clientY, true);
      }
    },
    [applyZoomAtPoint, resetTransform],
  );

  const finishClose = useCallback(() => {
    clearCloseTimer();
    stopAnimation();
    closingRef.current = false;
    dialogEnteredRef.current = false;
    prevTrackOpenRef.current = false;
    setRendered(false);
    const dialog = dialogRef.current;
    if (dialog && (dialog.open || dialog.hasAttribute('open'))) {
      if (typeof dialog.close === 'function') {
        dialog.close();
      } else {
        dialog.removeAttribute('open');
      }
    }
  }, [clearCloseTimer, stopAnimation]);

  const animateClose = useCallback(
    (mode: 'fade' | 'swipe-down', notifyParent: boolean) => {
      if (closingRef.current) return;
      if (import.meta.env.MODE === 'test' || prefersReducedMotion()) {
        finishClose();
        if (notifyParent) onIndexChange(null);
        return;
      }

      closingRef.current = true;
      stopAnimation();

      const backdrop = backdropRef.current;
      const dismissWrap = dismissWrapRef.current;

      if (backdrop) {
        backdrop.style.transition = `opacity ${EXIT_DURATION_MS}ms ease-out`;
        backdrop.style.opacity = '0';
      }
      for (const el of [chromeTopRef.current, chromeNavRef.current, chromeBottomRef.current]) {
        if (!el) continue;
        el.style.transition = `opacity ${Math.round(EXIT_DURATION_MS * 0.7)}ms ease-out`;
        el.style.opacity = '0';
      }
      if (dismissWrap) {
        if (mode === 'swipe-down') {
          const exitY = Math.max(window.innerHeight * 0.72, viewRef.current.dismissY + 260);
          dismissWrap.style.transition = `transform ${EXIT_DURATION_MS}ms cubic-bezier(0.32, 0.72, 0, 1), opacity ${EXIT_DURATION_MS}ms ease-out`;
          dismissWrap.style.transform = `translate3d(0, ${Math.round(exitY)}px, 0) scale(0.74)`;
          dismissWrap.style.opacity = '0';
        } else {
          dismissWrap.style.transition = `transform ${EXIT_DURATION_MS}ms cubic-bezier(0.32, 0.72, 0, 1), opacity ${EXIT_DURATION_MS}ms ease-out`;
          dismissWrap.style.transform = 'translate3d(0, 8px, 0) scale(0.95)';
          dismissWrap.style.opacity = '0';
        }
      }

      if (notifyParent) onIndexChange(null);
      clearCloseTimer();
      closeTimerRef.current = window.setTimeout(finishClose, EXIT_DURATION_MS + 20);
    },
    [clearCloseTimer, finishClose, onIndexChange, stopAnimation],
  );

  // Sync open/closed prop with smooth mount & exit animations
  useEffect(() => {
    if (isOpen && activeIndex !== null) {
      clearCloseTimer();
      closingRef.current = false;
      setLastValidIndex(activeIndex);
      setRendered(true);
      return;
    }
    if (shouldRender && !closingRef.current) {
      animateClose('fade', false);
    }
  }, [activeIndex, animateClose, clearCloseTimer, isOpen, shouldRender]);

  // Open native modal dialog & play entrance transition once per open cycle
  useEffect(() => {
    if (!shouldRender) return;
    const dialog = dialogRef.current;
    if (!dialog) return;

    if (!dialog.open) {
      if (typeof dialog.showModal === 'function') {
        dialog.showModal();
      } else {
        dialog.setAttribute('open', '');
      }
    }

    if (dialogEnteredRef.current) return;
    dialogEnteredRef.current = true;

    const backdrop = backdropRef.current;
    const dismissWrap = dismissWrapRef.current;
    if (!backdrop || !dismissWrap) return;

    if (import.meta.env.MODE === 'test' || prefersReducedMotion()) {
      backdrop.style.transition = 'none';
      backdrop.style.opacity = '1';
      dismissWrap.style.transition = 'none';
      dismissWrap.style.transform = 'translate3d(0, 0, 0) scale(1)';
      dismissWrap.style.opacity = '1';
      return;
    }

    backdrop.style.transition = 'none';
    backdrop.style.opacity = '0';
    dismissWrap.style.transition = 'none';
    dismissWrap.style.transform = 'translate3d(0, 10px, 0) scale(0.96)';
    dismissWrap.style.opacity = '0';
    for (const el of [chromeTopRef.current, chromeNavRef.current, chromeBottomRef.current]) {
      if (!el) continue;
      el.style.transition = 'none';
      el.style.opacity = '0';
    }

    const raf = window.requestAnimationFrame(() => {
      void dismissWrap.offsetHeight;
      backdrop.style.transition = 'opacity 220ms ease-out';
      backdrop.style.opacity = '1';
      dismissWrap.style.transition =
        'transform 260ms cubic-bezier(0.22, 1, 0.36, 1), opacity 220ms ease-out';
      dismissWrap.style.transform = 'translate3d(0, 0, 0) scale(1)';
      dismissWrap.style.opacity = '1';
      for (const el of [chromeTopRef.current, chromeNavRef.current, chromeBottomRef.current]) {
        if (!el) continue;
        el.style.transition = 'opacity 220ms ease-out';
        el.style.opacity = '1';
      }
    });

    return () => window.cancelAnimationFrame(raf);
  }, [shouldRender]);

  // Reset per-slide zoom & slide track cleanly before paint when opening or changing activeIndex
  useLayoutEffect(() => {
    cancelPendingWrap();
    if (!isOpen || !shouldRender || !trackRef.current) {
      prevTrackOpenRef.current = false;
      prevMultiSlideRef.current = items.length > 1;
      return;
    }
    const wasOpen = prevTrackOpenRef.current;
    const isMulti = items.length > 1;
    const multiChanged = prevMultiSlideRef.current !== isMulti;
    prevTrackOpenRef.current = true;
    prevMultiSlideRef.current = isMulti;

    stopAnimation();
    // Clear previous slide image transform so non-active slides stay centered at 1x
    for (const img of imgRefs.current) {
      if (img) img.style.transform = '';
    }
    viewRef.current = { scale: 1, x: 0, y: 0, swipeX: 0, dismissY: 0 };
    targetRef.current = { scale: 1, x: 0, y: 0 };

    const wrapDir = wrapDirectionRef.current;
    wrapDirectionRef.current = null;
    const track = trackRef.current;

    if (
      wasOpen &&
      !multiChanged &&
      isMulti &&
      wrapDir &&
      track &&
      import.meta.env.MODE !== 'test' &&
      !prefersReducedMotion()
    ) {
      const cloneSlot = wrapDir === 'next' ? items.length + 1 : 0;
      const realSlot = safeIndex + 1;
      void track.offsetWidth;
      applyDom({ animateDismiss: false, animateTrack: true, trackSlotOverride: cloneSlot });

      const snap = () => {
        track.style.transition = 'none';
        track.style.transform = `translate3d(calc(${-realSlot * 100}% + 0px), 0, 0)`;
      };
      const onTransitionEnd = (ev: TransitionEvent) => {
        if (ev.target !== track || ev.propertyName !== 'transform') return;
        cancelPendingWrap(true);
      };
      const timerId = window.setTimeout(() => {
        cancelPendingWrap(true);
      }, 330);

      track.addEventListener('transitionend', onTransitionEnd);
      pendingWrapRef.current = {
        cleanup: () => {
          track.removeEventListener('transitionend', onTransitionEnd);
          window.clearTimeout(timerId);
        },
        snap,
      };
      syncZoomUi(1);
      return;
    }

    const shouldAnimateTrack = wasOpen && !multiChanged;
    if (shouldAnimateTrack && track) {
      // Ensure the browser commits the pre-transition swipeX offset before enabling the slide transition.
      void track.offsetWidth;
    }
    applyDom({ animateDismiss: false, animateTrack: shouldAnimateTrack });
    syncZoomUi(1);
  }, [activeIndex, applyDom, cancelPendingWrap, isOpen, items.length, safeIndex, shouldRender, stopAnimation, syncZoomUi]);

  useEffect(() => {
    return () => {
      cancelPendingWrap();
      stopAnimation();
      clearCloseTimer();
    };
  }, [cancelPendingWrap, clearCloseTimer, stopAnimation]);

  useEffect(() => {
    if (!isOpen) return;
    const el = thumbRefs.current[safeIndex];
    if (el && typeof el.scrollIntoView === 'function') {
      el.scrollIntoView({ behavior: 'smooth', inline: 'center', block: 'nearest' });
    }
  }, [isOpen, safeIndex]);

  const goPrev = useCallback(() => {
    if (items.length <= 1) return;
    const cur = safeIndexRef.current;
    if (cur === 0) {
      wrapDirectionRef.current = 'prev';
    }
    onIndexChange((cur - 1 + items.length) % items.length);
  }, [items.length, onIndexChange]);

  const goNext = useCallback(() => {
    if (items.length <= 1) return;
    const cur = safeIndexRef.current;
    if (cur === items.length - 1) {
      wrapDirectionRef.current = 'next';
    }
    onIndexChange((cur + 1) % items.length);
  }, [items.length, onIndexChange]);

  // Intercept wheel zoom, trackpad pinch, iOS Safari gesture events, and browser double-tap zoom
  useEffect(() => {
    if (!isOpen || !stageEl) return;

    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      e.stopPropagation();

      const delta =
        e.deltaMode === 1 ? e.deltaY * 18 : e.deltaMode === 2 ? e.deltaY * 120 : e.deltaY;
      const clampedDelta = Math.max(-220, Math.min(220, delta));
      const sensitivity = e.ctrlKey ? 0.006 : 0.0018;
      const factor = Math.exp(-clampedDelta * sensitivity);
      applyZoomAtPoint(targetRef.current.scale * factor, e.clientX, e.clientY, true);
    };

    const onTouchStart = (e: TouchEvent) => {
      if (e.touches.length >= 2) {
        e.preventDefault();
      }
    };

    const onTouchEnd = (e: TouchEvent) => {
      const target = e.target as HTMLElement | null;
      if (target?.closest('button, a')) return;
      const now = Date.now();
      if (now - lastTouchEndRef.current < 340) {
        // Prevent mobile browsers (especially iOS Safari) from zooming the page on double-tap
        e.preventDefault();
      }
      lastTouchEndRef.current = now;
    };

    const preventNativeGesture = (e: Event) => {
      e.preventDefault();
    };

    stageEl.addEventListener('wheel', onWheel, { passive: false });
    stageEl.addEventListener('touchstart', onTouchStart, { passive: false });
    stageEl.addEventListener('touchend', onTouchEnd, { passive: false });
    stageEl.addEventListener('gesturestart', preventNativeGesture, { passive: false });
    stageEl.addEventListener('gesturechange', preventNativeGesture, { passive: false });
    stageEl.addEventListener('gestureend', preventNativeGesture, { passive: false });

    return () => {
      stageEl.removeEventListener('wheel', onWheel);
      stageEl.removeEventListener('touchstart', onTouchStart);
      stageEl.removeEventListener('touchend', onTouchEnd);
      stageEl.removeEventListener('gesturestart', preventNativeGesture);
      stageEl.removeEventListener('gesturechange', preventNativeGesture);
      stageEl.removeEventListener('gestureend', preventNativeGesture);
    };
  }, [applyZoomAtPoint, isOpen, stageEl]);

  // Keyboard navigation & zoom shortcuts
  useEffect(() => {
    if (!isOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'ArrowLeft' && items.length > 1) {
        e.preventDefault();
        goPrev();
      } else if (e.key === 'ArrowRight' && items.length > 1) {
        e.preventDefault();
        goNext();
      } else if (e.key === '+' || e.key === '=') {
        e.preventDefault();
        applyZoomAtPoint(targetRef.current.scale * 1.35, undefined, undefined, false);
      } else if (e.key === '-') {
        e.preventDefault();
        applyZoomAtPoint(targetRef.current.scale / 1.35, undefined, undefined, false);
      } else if (e.key === '0') {
        e.preventDefault();
        resetTransform(true);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [applyZoomAtPoint, goNext, goPrev, isOpen, items.length, resetTransform]);

  const labelText =
    activeMedia?.label ?? `${fallbackTitle}${items.length > 1 ? ` ${safeIndex + 1}` : ''}`;

  return (
    <dialog
      ref={dialogRef}
      aria-label={labelText}
      onPointerDown={(e) => e.stopPropagation()}
      onPointerUp={(e) => e.stopPropagation()}
      onCancel={(e) => {
        e.preventDefault();
        animateClose('fade', true);
      }}
      className="horus-lightbox m-0 h-dvh max-h-none w-screen max-w-none overflow-hidden border-0 bg-transparent p-0 text-white shadow-none touch-none open:flex open:flex-col"
    >
      {shouldRender && activeMedia && (
        <div className="relative flex h-full w-full flex-col select-none touch-none">
          {/* Pure GPU-composited backdrop (opacity-only, zero blur repaints during gestures) */}
          <div
            ref={backdropRef}
            aria-hidden="true"
            className="pointer-events-none absolute inset-0 bg-black/92 will-change-[opacity]"
          />

          {/* Minimal Floating Top Bar */}
          <div
            ref={chromeTopRef}
            className="pointer-events-none absolute inset-x-0 top-0 z-20 flex items-center justify-between gap-3 px-3 pt-[max(0.75rem,env(safe-area-inset-top,0px))] pb-3 sm:px-6 sm:pt-4"
          >
            <div className="pointer-events-auto flex min-w-0 items-center gap-2 rounded-full bg-black/50 px-3 py-1.5 text-white/95 backdrop-blur-sm">
              <span className="truncate text-[13px] font-medium sm:text-[13.5px]">
                {labelText}
              </span>
              {items.length > 1 && (
                <span className="shrink-0 text-[12px] text-white/60 tabular-nums">
                  {safeIndex + 1} / {items.length}
                </span>
              )}
            </div>

            <div className="pointer-events-auto flex shrink-0 items-center gap-0.5 rounded-full bg-black/55 p-1 text-white/90 backdrop-blur-sm touch-manipulation">
              <button
                type="button"
                onClick={() => applyZoomAtPoint(targetRef.current.scale / 1.35, undefined, undefined, false)}
                disabled={zoomPct <= 101}
                aria-label="Zoom out"
                title="Zoom out (-)"
                className="inline-flex h-8 w-8 items-center justify-center rounded-full transition-colors hover:bg-white/15 hover:text-white disabled:opacity-35 cursor-pointer disabled:cursor-default touch-manipulation"
              >
                <Minus size={14} strokeWidth={1.75} aria-hidden="true" />
              </button>

              <button
                type="button"
                onClick={() => resetTransform(true)}
                disabled={zoomPct <= 101}
                aria-label={`Reset zoom (${zoomPct}%)`}
                title="Reset zoom (0)"
                className="inline-flex h-8 min-w-[46px] items-center justify-center gap-1 rounded-full px-1.5 text-[11.5px] font-medium tabular-nums transition-colors hover:bg-white/15 hover:text-white disabled:opacity-75 cursor-pointer disabled:cursor-default touch-manipulation"
              >
                {zoomPct > 101 && <RotateCcw size={11} strokeWidth={1.75} aria-hidden="true" />}
                <span ref={zoomLabelRef}>{zoomPct}%</span>
              </button>

              <button
                type="button"
                onClick={() => applyZoomAtPoint(targetRef.current.scale * 1.35, undefined, undefined, false)}
                disabled={zoomPct >= MAX_SCALE * 100}
                aria-label="Zoom in"
                title="Zoom in (+)"
                className="inline-flex h-8 w-8 items-center justify-center rounded-full transition-colors hover:bg-white/15 hover:text-white disabled:opacity-35 cursor-pointer disabled:cursor-default touch-manipulation"
              >
                <Plus size={14} strokeWidth={1.75} aria-hidden="true" />
              </button>

              {(() => {
                const safeOriginalUrl = sanitizeExternalUrl(activeMedia.url);
                if (!safeOriginalUrl) return null;
                return (
                  <>
                    <span className="mx-0.5 h-3.5 w-px bg-white/20" aria-hidden="true" />
                    <a
                      href={safeOriginalUrl}
                      target="_blank"
                      rel="noopener noreferrer"
                      aria-label="Open original image"
                      title="Open original"
                      className="inline-flex h-8 w-8 items-center justify-center rounded-full transition-colors hover:bg-white/15 hover:text-white touch-manipulation"
                    >
                      <ExternalLink size={13.5} strokeWidth={1.65} aria-hidden="true" />
                    </a>
                  </>
                );
              })()}

              <button
                type="button"
                onClick={(e) => {
                  e.stopPropagation();
                  animateClose('fade', true);
                }}
                aria-label="Close preview"
                title="Close (Esc)"
                className="inline-flex h-8 w-8 items-center justify-center rounded-full transition-colors hover:bg-white/15 hover:text-white cursor-pointer touch-manipulation"
              >
                <X size={16} strokeWidth={1.75} aria-hidden="true" />
              </button>
            </div>
          </div>

          {/* Interactive Stage: Pinch Zoom + Pan, Double-Click/Tap Zoom, Swipe Slides, Swipe Down to Close */}
          <div
            ref={setStageNode}
            onDoubleClick={(e) => {
              // Ignore synthetic dblclick fired right after a touch double-tap
              if (Date.now() - lastTouchPointerUpRef.current < 500) {
                e.preventDefault();
                return;
              }
              if ((e.target as HTMLElement).closest('button, a')) return;
              if ((e.target as HTMLElement).tagName !== 'IMG' && viewRef.current.scale <= 1.01) return;
              e.preventDefault();
              e.stopPropagation();
              toggleDoubleZoom(e.clientX, e.clientY);
            }}
            onPointerDown={(e) => {
              if (closingRef.current) return;
              if (e.pointerType === 'mouse' && e.button !== 0) return;
              if ((e.target as HTMLElement).closest('button, a')) return;

              activePointersRef.current.set(e.pointerId, { x: e.clientX, y: e.clientY });

              // Start 2-finger pinch zoom + simultaneous two-finger pan
              if (activePointersRef.current.size === 2) {
                const pts = Array.from(activePointersRef.current.values());
                const p0 = pts[0]!;
                const p1 = pts[1]!;
                stopAnimation();
                dragRef.current.active = false;
                viewRef.current.swipeX = 0;
                viewRef.current.dismissY = 0;
                pinchRef.current = {
                  active: true,
                  initialDist: Math.max(10, Math.hypot(p1.x - p0.x, p1.y - p0.y)),
                  initialScale: viewRef.current.scale,
                  initialX: viewRef.current.x,
                  initialY: viewRef.current.y,
                  initialMidX: (p0.x + p1.x) / 2,
                  initialMidY: (p0.y + p1.y) / 2,
                };
                applyDom();
                return;
              }

              stopAnimation();
              cancelPendingWrap(true);
              if (trackRef.current) {
                trackRef.current.style.transition = 'none';
              }
              const isPan = viewRef.current.scale > SLIGHT_ZOOM_SWIPE_SCALE;
              dragRef.current = {
                active: true,
                mode: isPan ? 'pan' : 'gesture',
                axis: 'none',
                pointerId: e.pointerId,
                startX: e.clientX,
                startY: e.clientY,
                originX: viewRef.current.x,
                originY: viewRef.current.y,
                startedAt: performance.now(),
                moved: false,
                captured: false,
                samples: [{ x: e.clientX, y: e.clientY, t: performance.now() }],
              };
            }}
            onPointerMove={(e) => {
              if (activePointersRef.current.has(e.pointerId)) {
                activePointersRef.current.set(e.pointerId, { x: e.clientX, y: e.clientY });
              }

              const pinch = pinchRef.current;
              if (pinch?.active && activePointersRef.current.size >= 2) {
                const pts = Array.from(activePointersRef.current.values());
                const p0 = pts[0]!;
                const p1 = pts[1]!;
                const dist = Math.hypot(p1.x - p0.x, p1.y - p0.y);
                const curMidX = (p0.x + p1.x) / 2;
                const curMidY = (p0.y + p1.y) / 2;
                const nextScale = Math.max(
                  MIN_SCALE,
                  Math.min(MAX_SCALE, pinch.initialScale * (dist / pinch.initialDist)),
                );
                const stage = stageRef.current;
                if (stage) {
                  const rect = stage.getBoundingClientRect();
                  const cx = pinch.initialMidX - (rect.left + rect.width / 2);
                  const cy = pinch.initialMidY - (rect.top + rect.height / 2);
                  const ratio = nextScale / pinch.initialScale;
                  const deltaMidX = curMidX - pinch.initialMidX;
                  const deltaMidY = curMidY - pinch.initialMidY;
                  const nextPan = clampPan(
                    cx - ratio * (cx - pinch.initialX) + deltaMidX,
                    cy - ratio * (cy - pinch.initialY) + deltaMidY,
                    nextScale,
                  );
                  viewRef.current.scale = nextScale;
                  viewRef.current.x = nextPan.x;
                  viewRef.current.y = nextPan.y;
                  targetRef.current = { scale: nextScale, x: nextPan.x, y: nextPan.y };
                  applyDom();
                }
                return;
              }

              const ds = dragRef.current;
              if (!ds.active || ds.pointerId !== e.pointerId) return;
              const dx = e.clientX - ds.startX;
              const dy = e.clientY - ds.startY;
              const dist = Math.hypot(dx, dy);

              if (!ds.moved && dist > 6) {
                ds.moved = true;
                setCursorMode('grabbing');
                if (!ds.captured && typeof e.currentTarget.setPointerCapture === 'function') {
                  try {
                    e.currentTarget.setPointerCapture(e.pointerId);
                    ds.captured = true;
                  } catch {
                    // ignore synthetic pointer capture errors
                  }
                }
              }
              if (!ds.moved) return;

              const now = performance.now();
              ds.samples.push({ x: e.clientX, y: e.clientY, t: now });
              while (ds.samples.length > 2 && now - ds.samples[0]!.t > 90) {
                ds.samples.shift();
              }

              if (ds.mode === 'pan') {
                const rawX = ds.originX + dx;
                const rawY = ds.originY + dy;
                const bounds = computePanBounds(viewRef.current.scale);
                const clampedX = Math.max(-bounds.maxX, Math.min(bounds.maxX, rawX));
                const clampedY = Math.max(-bounds.maxY, Math.min(bounds.maxY, rawY));
                viewRef.current.x = clampedX;
                viewRef.current.y = clampedY;
                targetRef.current.x = clampedX;
                targetRef.current.y = clampedY;
                if (items.length > 1) {
                  viewRef.current.swipeX = rawX - clampedX;
                }
                applyDom();
                return;
              }

              if (ds.axis === 'none') {
                ds.axis = Math.abs(dy) >= Math.abs(dx) && dy > 0 ? 'y' : 'x';
              }

              if (ds.axis === 'y') {
                // Smooth 1:1 tracking downward, gentle resistance if pulled back above 0
                viewRef.current.dismissY = dy >= 0 ? dy : dy * 0.2;
                applyDom();
              } else if (ds.axis === 'x' && items.length > 1) {
                viewRef.current.swipeX = dx;
                applyDom();
              }
            }}
            onPointerUp={(e) => {
              activePointersRef.current.delete(e.pointerId);
              if (e.pointerType !== 'mouse') {
                lastTouchPointerUpRef.current = Date.now();
              }

              if (pinchRef.current?.active) {
                if (activePointersRef.current.size < 2) {
                  pinchRef.current = null;
                  if (viewRef.current.scale <= 1.05) {
                    resetTransform(true);
                  } else {
                    syncZoomUi(viewRef.current.scale);
                  }
                }
                return;
              }

              const ds = dragRef.current;
              if (!ds.active || ds.pointerId !== e.pointerId) return;
              ds.active = false;
              setCursorMode(viewRef.current.scale > 1.01 ? 'grab' : 'zoom-in');

              if (
                ds.captured &&
                typeof e.currentTarget.hasPointerCapture === 'function' &&
                e.currentTarget.hasPointerCapture(e.pointerId)
              ) {
                e.currentTarget.releasePointerCapture(e.pointerId);
              }

              const firstSample = ds.samples[0];
              const lastSample = ds.samples[ds.samples.length - 1];
              const sampleDt =
                firstSample && lastSample ? Math.max(1, lastSample.t - firstSample.t) : 100;

              if (ds.mode === 'gesture' && ds.axis === 'y') {
                const dy = viewRef.current.dismissY;
                const velocityY =
                  firstSample && lastSample ? (lastSample.y - firstSample.y) / sampleDt : 0;
                if (dy >= DISMISS_DRAG_Y_PX || (dy > 34 && velocityY > DISMISS_VELOCITY_PX_MS)) {
                  animateClose('swipe-down', true);
                  return;
                }
                viewRef.current.dismissY = 0;
                applyDom({ animateDismiss: true });
                return;
              }

              if (ds.mode === 'pan' && ds.moved && items.length > 1) {
                const swipeDx = viewRef.current.swipeX;
                if (Math.abs(swipeDx) > 0) {
                  const velocityX =
                    firstSample && lastSample
                      ? Math.abs(lastSample.x - firstSample.x) / sampleDt
                      : 0;
                  const stageW = stageRef.current?.clientWidth || 600;
                  const panSwipeThreshold = Math.min(72, stageW * 0.12);
                  viewRef.current.swipeX = 0;
                  if (
                    Math.abs(swipeDx) >= panSwipeThreshold ||
                    (Math.abs(swipeDx) > 16 && velocityX > 0.3)
                  ) {
                    if (swipeDx < 0) {
                      goNext();
                      return;
                    }
                    if (swipeDx > 0) {
                      goPrev();
                      return;
                    }
                  }
                  applyDom({ animateTrack: true });
                  return;
                }
              }

              if (ds.mode === 'gesture' && ds.axis === 'x' && ds.moved && items.length > 1) {
                const dx = e.clientX - ds.startX;
                const velocityX =
                  firstSample && lastSample
                    ? Math.abs(lastSample.x - firstSample.x) / sampleDt
                    : 0;
                const stageW = stageRef.current?.clientWidth || 600;
                const threshold = Math.min(100, stageW * 0.16);
                viewRef.current.swipeX = 0;
                if (Math.abs(dx) >= threshold || (Math.abs(dx) > 26 && velocityX > 0.35)) {
                  if (dx < 0) {
                    goNext();
                    return;
                  }
                  if (dx > 0) {
                    goPrev();
                    return;
                  }
                }
                applyDom({ animateTrack: true });
                return;
              }

              if (ds.moved) return;

              // Tap / click outside the image closes the pop-up at any zoom level
              const targetEl = e.target as HTMLElement;
              if (targetEl.tagName !== 'IMG') {
                animateClose('fade', true);
                return;
              }

              // Touch / pen double-tap zoom (mouse uses onDoubleClick above)
              if (
                e.pointerType !== 'mouse' &&
                (targetEl.tagName === 'IMG' || viewRef.current.scale > 1.01)
              ) {
                const now = Date.now();
                const prev = lastTapRef.current;
                if (
                  prev &&
                  now - prev.time < 300 &&
                  Math.hypot(e.clientX - prev.x, e.clientY - prev.y) < 32
                ) {
                  lastTapRef.current = null;
                  toggleDoubleZoom(e.clientX, e.clientY);
                } else {
                  lastTapRef.current = { time: now, x: e.clientX, y: e.clientY };
                }
              }
            }}
            onPointerCancel={(e) => {
              activePointersRef.current.delete(e.pointerId);
              pinchRef.current = null;
              dragRef.current.active = false;
              setCursorMode(viewRef.current.scale > 1.01 ? 'grab' : 'zoom-in');
              viewRef.current.swipeX = 0;
              viewRef.current.dismissY = 0;
              applyDom({ animateDismiss: true, animateTrack: true });
            }}
            className={clsx(
              'relative z-10 flex-1 overflow-hidden touch-none',
              cursorMode === 'grabbing'
                ? 'cursor-grabbing'
                : cursorMode === 'grab'
                  ? 'cursor-grab'
                  : 'cursor-zoom-in',
            )}
          >
            <div ref={dismissWrapRef} className="h-full w-full will-change-transform touch-none">
              <div
                ref={trackRef}
                data-lightbox-track="true"
                className="flex h-full w-full will-change-transform touch-none"
              >
                {items.length > 1 && (
                  <div
                    aria-hidden="true"
                    data-lightbox-clone="true"
                    className="flex h-full w-full shrink-0 items-center justify-center px-3 pt-16 pb-20 touch-none sm:px-14 sm:pt-18 sm:pb-24"
                  >
                    <img
                      src={normalizeImageUrl(items[items.length - 1]!.url) ?? undefined}
                      alt=""
                      loading="eager"
                      referrerPolicy="no-referrer"
                      draggable={false}
                      className="max-h-full max-w-full rounded-[6px] object-contain will-change-transform touch-none select-none drop-shadow-2xl"
                    />
                  </div>
                )}
                {items.map((media, idx) => {
                  const slideAlt =
                    media.label ?? `${fallbackTitle}${items.length > 1 ? ` ${idx + 1}` : ''}`;
                  return (
                    <div
                      key={`${media.url}-${idx}`}
                      data-lightbox-slide="true"
                      className="flex h-full w-full shrink-0 items-center justify-center px-3 pt-16 pb-20 touch-none sm:px-14 sm:pt-18 sm:pb-24"
                    >
                      <img
                        ref={(el) => {
                          imgRefs.current[idx] = el;
                        }}
                        src={normalizeImageUrl(media.url) ?? undefined}
                        alt={slideAlt}
                        loading={Math.abs(idx - safeIndex) <= 1 ? 'eager' : 'lazy'}
                        referrerPolicy="no-referrer"
                        draggable={false}
                        className="max-h-full max-w-full rounded-[6px] object-contain will-change-transform touch-none select-none drop-shadow-2xl"
                      />
                    </div>
                  );
                })}
                {items.length > 1 && (
                  <div
                    aria-hidden="true"
                    data-lightbox-clone="true"
                    className="flex h-full w-full shrink-0 items-center justify-center px-3 pt-16 pb-20 touch-none sm:px-14 sm:pt-18 sm:pb-24"
                  >
                    <img
                      src={normalizeImageUrl(items[0]!.url) ?? undefined}
                      alt=""
                      loading="eager"
                      referrerPolicy="no-referrer"
                      draggable={false}
                      className="max-h-full max-w-full rounded-[6px] object-contain will-change-transform touch-none select-none drop-shadow-2xl"
                    />
                  </div>
                )}
              </div>
            </div>
          </div>

          {/* Minimal Floating Prev / Next Controls */}
          {items.length > 1 && (
            <div ref={chromeNavRef}>
              <button
                type="button"
                onClick={goPrev}
                aria-label="Previous image"
                className="absolute top-1/2 left-2 z-20 hidden h-10 w-10 -translate-y-1/2 items-center justify-center rounded-full bg-black/50 text-white/90 backdrop-blur-sm transition-colors hover:bg-black/75 hover:text-white cursor-pointer touch-manipulation sm:left-5 sm:inline-flex"
              >
                <ChevronLeft size={20} strokeWidth={1.75} aria-hidden="true" />
              </button>
              <button
                type="button"
                onClick={goNext}
                aria-label="Next image"
                className="absolute top-1/2 right-2 z-20 hidden h-10 w-10 -translate-y-1/2 items-center justify-center rounded-full bg-black/50 text-white/90 backdrop-blur-sm transition-colors hover:bg-black/75 hover:text-white cursor-pointer touch-manipulation sm:right-5 sm:inline-flex"
              >
                <ChevronRight size={20} strokeWidth={1.75} aria-hidden="true" />
              </button>
            </div>
          )}

          {/* Minimal Scrollable Bottom Thumbnails */}
          {items.length > 1 && (
            <div
              ref={chromeBottomRef}
              className="pointer-events-none absolute inset-x-0 bottom-0 z-20 flex justify-center px-3 pb-[max(0.75rem,env(safe-area-inset-bottom,0px))] sm:px-6 sm:pb-4"
            >
              <div className="pointer-events-auto flex max-w-full items-center gap-1.5 overflow-x-auto rounded-[12px] bg-black/55 p-1.5 backdrop-blur-md touch-manipulation">
                {items.map((thumb, idx) => (
                  <button
                    key={`${thumb.url}-thumb-${idx}`}
                    ref={(el) => {
                      thumbRefs.current[idx] = el;
                    }}
                    type="button"
                    onClick={() => onIndexChange(idx)}
                    aria-label={thumb.label ?? `Select image ${idx + 1}`}
                    aria-current={idx === safeIndex ? 'true' : undefined}
                    className={clsx(
                      'relative h-10 w-14 shrink-0 overflow-hidden rounded-[7px] border transition-all cursor-pointer touch-manipulation sm:h-11 sm:w-16',
                      idx === safeIndex
                        ? 'border-white opacity-100 ring-1 ring-white/80'
                        : 'border-transparent opacity-50 hover:opacity-85',
                    )}
                  >
                    <img
                      src={normalizeImageUrl(thumb.url) ?? undefined}
                      alt=""
                      loading="lazy"
                      referrerPolicy="no-referrer"
                      className="h-full w-full object-cover"
                    />
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>
      )}
    </dialog>
  );
}
