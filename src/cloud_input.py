"""Cloud-only cursor styling and Windows SendInput handling for GeForce NOW."""
import asyncio
import threading
import time

import cv2

from ok import Logger, TriggerTask, og
from ok.device.interaction_methods.browser import BrowserInteraction
from ok.task.exceptions import TaskDisabledException

from src import cloud_compat, gfn_mouse
from src.utils import clock

logger = Logger.get_logger(__name__)

KEY_HIDE_CURSOR = "Hide System Cursor"

# WebRTC frames are already placed in the browser viewport by ok-script.
# CDP Mouse consumes CSS viewport coordinates, not decoded stream pixels.
GFN_POST_MOVE_SETTLE = 0.04
GFN_LOCK_CLICK_TIME = 0.02
GFN_POST_LOCK_SETTLE = 0.05
GFN_LOCK_POLL_INTERVAL = 0.01
GFN_WHEEL_STEP_SLEEP = 0.01
GFN_RETRY_INTERVAL = 0.25
GFN_FOCUS_RESUME_SETTLE = 0.15
GFN_TRANSIENT_RETRIES = 3
GFN_WAIT_LOG_INTERVAL = 5.0
GFN_SESSION_END_GRACE = 3.0
GFN_MIN_FRAME_WIDTH = 1920
GFN_MIN_FRAME_HEIGHT = 1080

_GFN_LIVE_STREAM_EXPR = """(
  Array.from(document.querySelectorAll('video')).some(
    v => v.srcObject && typeof v.srcObject.getVideoTracks === 'function'
         && v.srcObject.getVideoTracks().some(t => t.readyState === 'live')
         && v.videoWidth > 0
  ) || (window.__okPeerConnections || []).some(ref => {
    const pc = ref && typeof ref.deref === 'function' ? ref.deref() : null;
    if (!pc || pc.signalingState === 'closed' || typeof pc.getReceivers !== 'function') {
      return false;
    }
    return pc.getReceivers().some(r => {
      const t = r && r.track;
      return t && t.kind === 'video' && t.readyState === 'live' && !t.muted;
    });
  })
)"""

GFN_STREAM_ACTIVE_JS = f"() => Boolean({_GFN_LIVE_STREAM_EXPR})"

GFN_POINTER_STATE_JS = f"""() => ({{
  focused: document.hasFocus() && document.visibilityState === 'visible',
  locked: Boolean(document.pointerLockElement),
  inner: [window.innerWidth, window.innerHeight],
  origin: performance.timeOrigin,
  streamActive: Boolean({_GFN_LIVE_STREAM_EXPR})
}})"""

GFN_UNLOCK_JS = """() => {
  if (document.hasFocus() && document.pointerLockElement) document.exitPointerLock();
}"""

REMOVE_CURSOR_JS = """() => {
  window.__okNTECursor?.restore();
  return true;
}"""

# Hide system cursor only while a live WebRTC video track or pointer lock is active,
# so the user keeps a visible cursor while logging in on play.geforcenow.com.
SYNC_GFN_CURSOR_JS = f"""() => {{
  if (!document.documentElement) return null;
  const streamActive = Boolean({_GFN_LIVE_STREAM_EXPR});
  const active = Boolean(document.pointerLockElement) || streamActive;
  if (!active) {{
    window.__okNTECursor?.restore();
    return streamActive;
  }}
  if (window.__okNTECursor) return streamActive;
  const style = document.createElement('style');
  style.textContent = '* {{ cursor: none !important; }}';
  const install = () => {{
    if (!style.isConnected && document.documentElement) {{
      (document.head || document.documentElement).appendChild(style);
    }}
  }};
  install();
  const observer = new MutationObserver(install);
  observer.observe(document, {{childList: true, subtree: true}});
  const restore = () => {{
    observer.disconnect();
    window.removeEventListener('pagehide', restore);
    style.remove();
    delete window.__okNTECursor;
  }};
  window.addEventListener('pagehide', restore);
  window.__okNTECursor = {{style, restore}};
  return streamActive;
}}"""


def _enabled(key):
    return cloud_compat._settings().get(key, True)


def _evaluate(capture, page, script):
    async def evaluate():
        return page.is_closed() or await page.evaluate(script)

    if page.is_closed():
        return True
    if not capture.loop.is_running():
        return False
    return capture.run_in_loop(evaluate())


def _evaluate_result(capture, page, script):
    async def evaluate():
        if page.is_closed():
            return None
        return await page.evaluate(script)

    if page is None or page.is_closed() or not capture.loop.is_running():
        return None
    return capture.run_in_loop(evaluate())


class GfnSessionEndedError(RuntimeError):
    """Input attempted while no GeForce NOW game stream is active."""


def _pause_for_gfn_session_end():
    executor = getattr(og, "executor", None)
    if executor is not None:
        disabled = set()
        current_task = getattr(executor, "current_task", None)
        if current_task is not None and not isinstance(current_task, TriggerTask):
            disable = getattr(current_task, "disable", None)
            if callable(disable):
                disable()
                disabled.add(id(current_task))
        for task in getattr(executor, "onetime_tasks", None) or ():
            if (
                id(task) not in disabled
                and getattr(task, "enabled", False)
                and not isinstance(task, TriggerTask)
            ):
                disable = getattr(task, "disable", None)
                if callable(disable):
                    disable()
                    disabled.add(id(task))
        if not getattr(executor, "paused", False):
            pause = getattr(executor, "pause", None)
            if callable(pause):
                pause()
    try:
        from ok.core.events import communicate

        communicate.notification.emit(
            "GeForce NOW session ended; paused automation", None, True, True, "start", None, None
        )
    except Exception:
        pass


def note_gfn_stream_state(capture, active: bool) -> bool:
    """Track live GFN stream state and pause automation after grace when a session ends."""
    if active:
        if getattr(capture, "_gfn_session_ended", False):
            logger.info("GeForce NOW game stream is active again; cleared session-ended state")
        capture._gfn_stream_active = True
        capture._gfn_stream_seen = True
        capture._gfn_stream_lost_since = clock.UNSET
        capture._gfn_session_ended = False
        return False

    capture._gfn_stream_active = False
    if not getattr(capture, "_gfn_stream_seen", False):
        return False
    if getattr(capture, "_gfn_session_ended", False):
        return True
    lost_since = getattr(capture, "_gfn_stream_lost_since", clock.UNSET)
    now = clock.now()
    if not lost_since:
        capture._gfn_stream_lost_since = now
        logger.warning(
            "GeForce NOW game stream lost; pausing input and waiting "
            f"{GFN_SESSION_END_GRACE:.1f}s to confirm session end"
        )
        return False
    if (now - lost_since) >= GFN_SESSION_END_GRACE:
        capture._gfn_session_ended = True
        logger.warning("GeForce NOW session ended; stopping input and pausing automation")
        _pause_for_gfn_session_end()
        return True
    return False


class _GfnFocusWaitError(RuntimeError):
    """Transient focus, foreground, or occlusion loss; wait for the user to return."""


class _GfnTransientInputError(RuntimeError):
    """Transient input interference while foreground; safe to retry a few times."""


class GeForceNowBrowserInteraction(BrowserInteraction):
    """Use native Pointer Lock and Windows SendInput for GeForce NOW Web."""

    def __init__(
        self,
        capture,
        *,
        max_transient_retries=GFN_TRANSIENT_RETRIES,
        focus_wait_timeout=None,
    ):
        super().__init__(capture)
        self.max_transient_retries = max_transient_retries
        self.focus_wait_timeout = focus_wait_timeout

    def _check_stream_state(self):
        if getattr(self.capture, "_gfn_session_ended", False):
            raise TaskDisabledException()
        if getattr(self.capture, "_gfn_stream_active", None) is False:
            if getattr(self.capture, "_gfn_stream_seen", False):
                if note_gfn_stream_state(self.capture, False):
                    raise TaskDisabledException()
            else:
                raise GfnSessionEndedError(
                    "GFN game stream is not active; start the game on GeForce NOW first"
                )

    def _check_can_continue(self):
        self._check_stream_state()
        executor = getattr(og, "executor", None)
        if executor is not None:
            exit_event = getattr(executor, "exit_event", None)
            if exit_event is not None and exit_event.is_set():
                raise RuntimeError("GFN input cancelled; application exiting")
            check_enabled = getattr(executor, "check_enabled", None)
            if callable(check_enabled):
                check_enabled(check_pause=False)
            current_task = getattr(executor, "current_task", None)
            if isinstance(current_task, TriggerTask):
                onetime_tasks = getattr(executor, "onetime_tasks", None) or ()
                if any(getattr(task, "enabled", False) for task in onetime_tasks):
                    raise TaskDisabledException()
        page = getattr(self.capture, "page", None)
        loop = getattr(self.capture, "loop", None)
        if page is None or page.is_closed() or loop is None or not loop.is_running():
            raise RuntimeError("GFN input cancelled; browser page closed")

    def _is_executor_paused(self) -> bool:
        executor = getattr(og, "executor", None)
        if executor is None:
            return False
        blocked = getattr(executor, "blocked_by_pause", None)
        paused = bool(blocked()) if callable(blocked) else bool(getattr(executor, "paused", False))
        current_task = getattr(executor, "current_task", None)
        return bool(paused or (current_task is not None and getattr(current_task, "paused", False)))

    def _sleep_retry(self, duration):
        executor = getattr(og, "executor", None)
        exit_event = getattr(executor, "exit_event", None) if executor is not None else None
        if exit_event is not None:
            exit_event.wait(duration)
        else:
            time.sleep(duration)

    def _wait_for_foreground(
        self,
        reason="GFN browser is not foreground",
        *,
        started=None,
        last_log=clock.UNSET,
    ):
        waited = False
        if started is None:
            started = clock.now()
        while True:
            self._check_can_continue()
            hwnd = gfn_mouse.sync_browser_hwnd(self.capture)
            if (
                not self._is_executor_paused()
                and getattr(self.capture, "_gfn_stream_active", None) is not False
                and gfn_mouse.driver.foreground(hwnd)
            ):
                if waited:
                    self._sleep_retry(GFN_FOCUS_RESUME_SETTLE)
                    self._check_can_continue()
                    hwnd = gfn_mouse.sync_browser_hwnd(self.capture)
                    if (
                        self._is_executor_paused()
                        or getattr(self.capture, "_gfn_stream_active", None) is False
                        or not gfn_mouse.driver.foreground(hwnd)
                    ):
                        continue
                    logger.info(
                        f"GFN input resumed after waiting {clock.now() - started:.1f}s"
                    )
                return waited, started, last_log
            now = clock.now()
            if self.focus_wait_timeout is not None and (now - started) >= self.focus_wait_timeout:
                raise RuntimeError(f"GFN input cancelled; {reason}")
            if not last_log or (now - last_log) >= GFN_WAIT_LOG_INTERVAL:
                logger.warning(
                    f"GFN input waiting ({reason}); switch back to the GFN browser to resume"
                )
                last_log = now
            waited = True
            self._sleep_retry(GFN_RETRY_INTERVAL)

    @staticmethod
    def _classify_error(exc) -> str:
        if isinstance(exc, _GfnFocusWaitError):
            return "focus"
        if isinstance(exc, _GfnTransientInputError):
            return "transient"
        if isinstance(exc, gfn_mouse.CloudInputError):
            msg = str(exc)
            if "not foreground" in msg or "covered" in msg:
                return "focus"
            if "do not match" in msg or "No browser renderer" in msg:
                return "transient"
            return "fatal"
        return "fatal"

    def _run_pointer(self, action):
        # BrowserCaptureMethod.run_in_loop logs and swallows coroutine errors.
        # Return (status, exc) so focus/transient errors wait and retry cleanly.
        transient_attempts = 0
        focus_wait_started = None
        last_focus_log = clock.UNSET
        retried = False

        while True:
            waited, _, last_focus_log = self._wait_for_foreground(
                started=focus_wait_started,
                last_log=last_focus_log,
            )
            if waited:
                retried = True
                transient_attempts = 0
                focus_wait_started = None

            async def run():
                try:
                    page = self.capture.page
                    await action(page)
                    return ("ok", None)
                except Exception as exc:
                    return (self._classify_error(exc), exc)

            outcome = self.capture.run_in_loop(run())
            if outcome == ("ok", None):
                if retried:
                    logger.info("GFN input recovered after retry")
                return
            if not isinstance(outcome, tuple) or len(outcome) != 2:
                self._check_can_continue()
                raise RuntimeError("GFN input cancelled; check game focus and pointer lock")

            kind, exc = outcome
            if kind == "fatal":
                raise exc
            if kind == "focus" or not gfn_mouse.driver.foreground(
                gfn_mouse.sync_browser_hwnd(self.capture)
            ):
                retried = True
                transient_attempts = 0
                now = clock.now()
                if focus_wait_started is None:
                    focus_wait_started = now
                if (
                    self.focus_wait_timeout is not None
                    and (now - focus_wait_started) >= self.focus_wait_timeout
                ):
                    raise RuntimeError(f"GFN input cancelled; {exc}") from exc
                if not last_focus_log or (now - last_focus_log) >= GFN_WAIT_LOG_INTERVAL:
                    logger.warning(
                        f"GFN input waiting ({exc}); switch back to the GFN browser to resume"
                    )
                    last_focus_log = now
                self._check_can_continue()
                self._sleep_retry(GFN_RETRY_INTERVAL)
                continue

            transient_attempts += 1
            if transient_attempts > self.max_transient_retries:
                raise RuntimeError(f"GFN input cancelled; {exc}") from exc
            retried = True
            logger.warning(
                f"GFN input transient error ({exc}); "
                f"retrying ({transient_attempts}/{self.max_transient_retries})"
            )
            self._check_can_continue()
            self._sleep_retry(GFN_RETRY_INTERVAL)

    async def _state(self, page, previous=None):
        if page is not self.capture.page or page.is_closed():
            raise RuntimeError("GFN page changed")
        state = await page.evaluate(GFN_POINTER_STATE_JS)
        stream_active = state.get("streamActive")
        if stream_active is True:
            note_gfn_stream_state(self.capture, True)
        elif stream_active is False:
            if note_gfn_stream_state(self.capture, False):
                raise TaskDisabledException()
            if not getattr(self.capture, "_gfn_stream_seen", False):
                raise GfnSessionEndedError(
                    "GFN game stream is not active; start the game on GeForce NOW first"
                )
            raise _GfnFocusWaitError("GFN stream interrupted; waiting before stopping")
        if not state["focused"]:
            raise _GfnFocusWaitError("Focus the GFN game before sending mouse input")
        if previous is not None and (
            state["origin"] != previous["origin"] or state["inner"] != previous["inner"]
        ):
            raise _GfnTransientInputError("GFN page or viewport changed during mouse input")
        return state

    def _clamp_viewport(self, state, x, y):
        width, height = state["inner"]
        return min(max(int(round(x)), 0), width - 1), min(max(int(round(y)), 0), height - 1)

    def _point(self, state, x, y):
        width, height = state["inner"]
        fw, fh = self.capture._size
        rect = getattr(self.capture, "_gfn_content_rect", None)
        if rect is not None:
            vp = getattr(self.capture, "_gfn_content_viewport", None)
            if (
                vp is None
                or abs(width - vp[0]) > 2
                or abs(height - vp[1]) > 2
            ):
                raise _GfnTransientInputError("GFN frame is stale after resize")
            cx, cy, cw, ch = rect
            if (
                cw <= 0
                or ch <= 0
                or cx < -2
                or cy < -2
                or cx + cw > width + 2
                or cy + ch > height + 2
            ):
                raise _GfnTransientInputError("GFN frame is stale after resize")
            if not (0 <= x < fw and 0 <= y < fh):
                raise ValueError("GFN target outside captured viewport")
            vx = cx + (x + 0.5) * cw / fw
            vy = cy + (y + 0.5) * ch / fh
            return min(max(int(vx), 0), width - 1), min(max(int(vy), 0), height - 1)
        if abs(width - fw) > 2 or abs(height - fh) > 2:
            raise _GfnTransientInputError("GFN frame is stale after resize")
        if not (0 <= x < fw and 0 <= y < fh):
            raise ValueError("GFN target outside captured viewport")
        return min(round(x), width - 1), min(round(y), height - 1)

    async def _verify_target(self, page, state):
        if (await self._state(page, state))["locked"]:
            raise _GfnTransientInputError("GFN pointer locked; switch to the game menu and retry")

    async def _prepare(self, page, x, y, *, native=False):
        state = await self._state(page)
        if (x, y) == (-1, -1):
            return None
        target = self._point(state, x, y)
        if state["locked"]:
            await page.evaluate(GFN_UNLOCK_JS)
            for _ in range(25):
                await asyncio.sleep(GFN_LOCK_POLL_INTERVAL)
                if not (await self._state(page, state))["locked"]:
                    break
            else:
                raise _GfnTransientInputError("GFN did not release pointer lock")
        if native:
            point = gfn_mouse.screen_point(self.capture, state["inner"], target)
            gfn_mouse.driver.move_to(*point)
        else:
            await page.mouse.move(*target)
        await asyncio.sleep(GFN_POST_MOVE_SETTLE)
        await self._verify_target(page, state)
        if native:
            if (
                point != gfn_mouse.screen_point(self.capture, state["inner"], target)
                or point != gfn_mouse.driver.position()
            ):
                raise _GfnTransientInputError("GFN cursor or renderer moved before click")
            logger.info(
                f"GFN Windows click viewport={target} screen={point} "
                f"initial_lock={state['locked']}"
            )
        return state

    async def _require_foreground(self):
        hwnd = gfn_mouse.sync_browser_hwnd(self.capture)
        if not gfn_mouse.driver.foreground(hwnd):
            raise _GfnFocusWaitError("GFN browser is not foreground")

    async def _acquire_lock_at(self, page, x, y):
        state = await self._prepare(page, x, y, native=True)
        driver = gfn_mouse.driver
        left_down, left_up, _ = gfn_mouse.BUTTONS["left"]
        driver.mouse(left_down)
        try:
            await asyncio.sleep(GFN_LOCK_CLICK_TIME)
        finally:
            driver.mouse(left_up)
        locked = False
        for _ in range(30):
            await asyncio.sleep(GFN_LOCK_POLL_INTERVAL)
            cur = await self._state(page, state)
            if cur["locked"]:
                locked = True
                break
        if locked:
            await asyncio.sleep(GFN_POST_LOCK_SETTLE)
            cur = await self._state(page, state)
            if not driver.foreground(self.capture.hwnd):
                raise _GfnFocusWaitError("GFN browser is not foreground")
            if not cur["locked"]:
                raise _GfnTransientInputError("GFN lost lock or focus after positioning cursor")
        return state, locked

    @staticmethod
    def _button(key):
        return key if key in ("right", "middle") else "left"

    def move(self, x, y):
        self._run_pointer(lambda page: self._prepare(page, x, y, native=True))

    def move_relative(self, dx, dy):
        async def act(page):
            await self._state(page)
            await self._require_foreground()
            gfn_mouse.driver.move_relative(dx, dy)

        self._run_pointer(act)

    def send_key(self, key, down_time=0.02):
        self._wait_for_foreground()
        super().send_key(key, down_time=down_time)

    def send_key_down(self, key):
        self._wait_for_foreground()
        super().send_key_down(key)

    def click(self, x=-1, y=-1, move_back=False, name=None, down_time=0.01, move=True, key="left"):
        async def act(page):
            button = self._button(key)
            down, up, _ = gfn_mouse.BUTTONS[button]
            driver = gfn_mouse.driver
            if move and (x, y) != (-1, -1):
                state, locked = await self._acquire_lock_at(page, x, y)
                if locked:
                    driver.mouse(down)
                    try:
                        await asyncio.sleep(down_time)
                    finally:
                        driver.mouse(up)
                    logger.info(
                        f"GFN Windows click delivered under native lock "
                        f"viewport={self._point(state, x, y)} button={button}"
                    )
                elif button != "left":
                    driver.mouse(down)
                    try:
                        await asyncio.sleep(down_time)
                    finally:
                        driver.mouse(up)
                return
            await self._state(page)
            await self._require_foreground()
            driver.mouse(down)
            try:
                await asyncio.sleep(down_time)
            finally:
                driver.mouse(up)

        self._run_pointer(act)

    def mouse_down(self, x=-1, y=-1, name=None, key="left"):
        async def act(page):
            down, _, _ = gfn_mouse.BUTTONS[self._button(key)]
            if (x, y) != (-1, -1):
                await self._acquire_lock_at(page, x, y)
            else:
                await self._state(page)
            await self._require_foreground()
            gfn_mouse.driver.mouse(down)

        self._run_pointer(act)

    def mouse_up(self, key="left"):
        _, up, _ = gfn_mouse.BUTTONS[self._button(key)]
        gfn_mouse.driver.mouse(up)

    def scroll(self, x, y, scroll_amount):
        async def act(page):
            if (x, y) != (-1, -1):
                await self._acquire_lock_at(page, x, y)
            else:
                await self._state(page)
            await self._require_foreground()
            steps = int(round(scroll_amount))
            if steps != 0:
                delta = 120 if steps > 0 else -120
                count = abs(steps)
                for i in range(count):
                    gfn_mouse.driver.wheel(delta)
                    if i + 1 < count:
                        await asyncio.sleep(GFN_WHEEL_STEP_SLEEP)

        self._run_pointer(act)
        time.sleep(0.02)

    def swipe(self, x1, y1, x2, y2, duration, settle_time=0):
        from ok.device.interaction_methods import drag

        async def act(page):
            state, locked = await self._acquire_lock_at(page, x1, y1)
            p1 = self._point(state, x1, y1)
            p2 = self._point(state, x2, y2)
            await asyncio.sleep(drag.HOVER)
            down, up, _ = gfn_mouse.BUTTONS["left"]
            driver = gfn_mouse.driver
            driver.mouse(down)
            try:
                await asyncio.sleep(drag.HOLD)
                cur_x, cur_y = p1
                for points, delay in (
                    (drag.drag_path(p1[0], p1[1], p2[0], p2[1], duration / 1000), drag.STEP),
                    (drag.end_hover(p2[0], p2[1]), 0.03),
                ):
                    for x, y in points:
                        tx, ty = self._clamp_viewport(state, x, y)
                        if locked:
                            cur = await self._state(page, state)
                            if not cur["locked"]:
                                raise _GfnTransientInputError("GFN lost pointer lock during swipe")
                            await self._require_foreground()
                            dx, dy = tx - cur_x, ty - cur_y
                            if dx or dy:
                                driver.move_relative(dx, dy)
                        else:
                            await self._verify_target(page, state)
                            point = gfn_mouse.screen_point(self.capture, state["inner"], (tx, ty))
                            driver.move_to(*point)
                        cur_x, cur_y = tx, ty
                        await asyncio.sleep(delay)
                if settle_time > 0:
                    await asyncio.sleep(settle_time)
            finally:
                driver.mouse(up)

        self._run_pointer(act)


def extract_gfn_webrtc_frame(
    frame, content_rect, element_rect, viewport_size=None, offset=(0.0, 0.0)
):
    """Extract the visible WebRTC video region without letterbox/pillarbox black bars.

    Returns (cropped_frame, mapped_rect, content_viewport) in CSS viewport pixels.
    """
    if frame is None or content_rect is None or element_rect is None:
        return None, None, None
    fh, fw = frame.shape[:2]
    cx, cy, cw, ch = content_rect
    ex, ey, ew, eh = element_rect
    cx, cy = float(cx) + float(offset[0]), float(cy) + float(offset[1])
    ex, ey = float(ex) + float(offset[0]), float(ey) + float(offset[1])
    cw, ch, ew, eh = float(cw), float(ch), float(ew), float(eh)
    if fw <= 0 or fh <= 0 or cw <= 0 or ch <= 0:
        return None, None, None
    if abs(ex) <= 1.0 and abs(ey) <= 1.0 and ew >= 640 and eh >= 360:
        content_viewport = (int(round(ew)), int(round(eh)))
    else:
        content_viewport = tuple(viewport_size) if viewport_size is not None else None
    left = max(cx, ex, 0.0)
    top = max(cy, ey, 0.0)
    right = min(cx + cw, ex + ew)
    bottom = min(cy + ch, ey + eh)
    if content_viewport is not None:
        right = min(right, float(content_viewport[0]))
        bottom = min(bottom, float(content_viewport[1]))
    if right - left < 1.0 or bottom - top < 1.0:
        return None, None, None
    sx, sy = fw / cw, fh / ch
    fx0 = max(0, int((left - cx) * sx))
    fy0 = max(0, int((top - cy) * sy))
    fx1 = min(fw, int(round((right - cx) * sx)))
    fy1 = min(fh, int(round((bottom - cy) * sy)))
    if fx1 <= fx0 or fy1 <= fy0:
        return None, None, None
    if (fx0, fy0, fx1, fy1) == (0, 0, fw, fh):
        out = frame
        mapped_rect = (cx, cy, cw, ch)
    else:
        out = frame[fy0:fy1, fx0:fx1]
        mapped_rect = (cx + fx0 / sx, cy + fy0 / sy, (fx1 - fx0) / sx, (fy1 - fy0) / sy)
    if out.shape[1] < GFN_MIN_FRAME_WIDTH or out.shape[0] < GFN_MIN_FRAME_HEIGHT:
        scale = max(GFN_MIN_FRAME_WIDTH / out.shape[1], GFN_MIN_FRAME_HEIGHT / out.shape[0])
        out = cv2.resize(
            out,
            (int(round(out.shape[1] * scale)), int(round(out.shape[0] * scale))),
            interpolation=cv2.INTER_LINEAR,
        )
    return out, mapped_rect, content_viewport


def install_gfn_webrtc_crop(capture):
    """Wrap BrowserCaptureMethod._webrtc_frame to strip black bars on GeForce NOW."""
    if not hasattr(capture, "_webrtc_frame") or getattr(capture, "_gfn_webrtc_wrapped", False):
        return False
    orig = capture._webrtc_frame
    capture._gfn_orig_webrtc_frame = orig
    capture._gfn_webrtc_wrapped = True
    warned_ratios = set()
    warned_low_res = set()

    def clear_content_state():
        capture._gfn_content_rect = None
        capture._gfn_content_viewport = None
        vp = getattr(capture, "_gfn_viewport_size", None)
        if vp is not None and getattr(capture, "_size", None) != vp:
            capture._size = vp

    def webrtc_frame():
        if not cloud_compat.is_geforce_now():
            clear_content_state()
            return orig()
        from ok.device.capture_methods.browser import TAP_CHECK_INTERVAL, TAP_RETRY_AFTER_FAILURE
        from ok.device.capture_methods.browser_webrtc import (
            STATUS_ENDED,
            WebRtcFrameReceiver,
            parse_message,
        )

        if capture._webrtc is None:
            capture._webrtc = WebRtcFrameReceiver()
        now = clock.now()
        if now >= capture._next_tap_check:
            capture._next_tap_check = now + TAP_CHECK_INTERVAL
            result, offset = capture._run_quietly(capture._install_tap_async()) or ("error", None)
            if result != "ok":
                if result == "ws-failed":
                    logger.warning(
                        "BrowserCaptureMethod page cannot connect to the WebRTC frame receiver; "
                        f"retrying in {TAP_RETRY_AFTER_FAILURE}s"
                    )
                    capture._next_tap_check = now + TAP_RETRY_AFTER_FAILURE
                capture._webrtc.disconnect()
                clear_content_state()
                return None
            capture._tap_offset = offset
        message = capture._webrtc.request()
        if message is None:
            clear_content_state()
            return None
        status, frame, content_rect, element_rect = parse_message(message)
        if status == STATUS_ENDED:
            note_gfn_stream_state(capture, False)
            capture._webrtc.disconnect()
            capture._next_tap_check = 0.0
        if frame is None:
            clear_content_state()
            return None
        raw_h, raw_w = frame.shape[:2]
        if (
            (raw_w < GFN_MIN_FRAME_WIDTH or raw_h < GFN_MIN_FRAME_HEIGHT)
            and (raw_w, raw_h) not in warned_low_res
        ):
            warned_low_res.add((raw_w, raw_h))
            logger.warning(
                f"GFN video stream dropped to {raw_w}x{raw_h}; upscaling to >=1920x1080; "
                "disable 'Adjust for poor network conditions' in GeForce NOW settings"
            )
        vp_fallback = getattr(capture, "_gfn_viewport_size", None) or getattr(capture, "_size", None)
        out, mapped_rect, content_viewport = extract_gfn_webrtc_frame(
            frame, content_rect, element_rect, vp_fallback, capture._tap_offset
        )
        if out is None:
            clear_content_state()
            return None
        fh, fw = out.shape[:2]
        note_gfn_stream_state(capture, True)
        capture._gfn_content_rect = mapped_rect
        capture._gfn_content_viewport = content_viewport
        if getattr(capture, "_size", None) != (fw, fh):
            capture._size = (fw, fh)
            logger.info(
                f"Updated GeForce NOW video frame size to {fw}x{fh} "
                f"(content_rect={tuple(round(v, 1) for v in mapped_rect)}, "
                f"viewport={content_viewport})"
            )
        if abs((fw / fh) - (16.0 / 9.0)) > 0.03 and (fw, fh) not in warned_ratios:
            warned_ratios.add((fw, fh))
            logger.warning(
                f"GFN video stream aspect ratio is {fw}x{fh} (not 16:9); "
                "set GeForce NOW streaming resolution to 2560x1440 or 1920x1080"
            )
        return out

    capture._webrtc_frame = webrtc_frame
    if hasattr(capture, "_start_browser_async") and not getattr(
        capture, "_gfn_start_wrapped", False
    ):
        orig_start = capture._start_browser_async
        capture._gfn_orig_start_browser_async = orig_start
        capture._gfn_start_wrapped = True

        async def start_browser_async():
            capture._gfn_starting = True
            try:
                result = await orig_start()
            finally:
                capture._gfn_starting = False
            gfn_mouse.sync_browser_hwnd(capture)
            return result

        capture._start_browser_async = start_browser_async
    logger.info("Installed GeForce NOW WebRTC letterbox/pillarbox crop")
    return True


def _is_browser_ready(capture) -> bool:
    if getattr(capture, "_gfn_starting", False):
        return False
    if (getattr(capture, "hwnd", 0) or 0) <= 0:
        return False
    if (
        getattr(capture, "global_config", None) is not None
        and getattr(capture, "_audio_mute", None) is None
    ):
        return False
    return True


def sync_gfn_interaction(manager=None):
    """Ensure GeForce NOW uses GeForceNowBrowserInteraction on the live device manager."""
    manager = manager if manager is not None else getattr(og, "device_manager", None)
    if manager is None:
        return False
    interaction = getattr(manager, "interaction", None)
    capture = getattr(manager, "capture_method", None)
    if not isinstance(interaction, BrowserInteraction) or capture is None:
        return False
    if cloud_compat.is_geforce_now():
        install_gfn_webrtc_crop(capture)
        if not isinstance(interaction, GeForceNowBrowserInteraction):
            manager.interaction = GeForceNowBrowserInteraction(capture)
            logger.info("Switched browser interaction to GeForceNowBrowserInteraction")
            return True
    elif isinstance(interaction, GeForceNowBrowserInteraction):
        capture._gfn_content_rect = None
        capture._gfn_content_viewport = None
        manager.interaction = BrowserInteraction(capture)
        logger.info("Restored browser interaction to BrowserInteraction")
        return True
    return False


class CloudCursor:
    """Single writer. Tracks native viewport size and hides cursor only during stream."""

    def __init__(self):
        self.current = None
        self._cleared_viewport_pages = set()

    def _sync_gfn_viewport(self, capture, page):
        if not cloud_compat.is_geforce_now():
            return
        if not _is_browser_ready(capture):
            return
        hwnd = gfn_mouse.sync_browser_hwnd(capture)
        if not isinstance(hwnd, int) or hwnd <= 0:
            return
        if page is None or page.is_closed() or not capture.loop.is_running():
            return
        key = (capture, page)
        if key not in self._cleared_viewport_pages:
            self._cleared_viewport_pages.add(key)

            async def clear_override():
                session = getattr(page, "_session", None)
                if session is not None:
                    await session.send("Emulation.clearDeviceMetricsOverride")
                return True

            try:
                capture.run_in_loop(clear_override())
                logger.info("Cleared CDP viewport override for GeForce NOW resizing")
            except Exception as exc:
                logger.debug(f"Could not clear GFN viewport override: {exc}")

        size = _evaluate(capture, page, "[window.innerWidth, window.innerHeight]")
        if (
            isinstance(size, (list, tuple))
            and len(size) == 2
            and all(isinstance(v, (int, float)) for v in size)
        ):
            w, h = int(round(size[0])), int(round(size[1]))
            old = getattr(capture, "_size", None)
            if w >= 640 and h >= 360:
                capture._gfn_viewport_size = (w, h)
                if getattr(capture, "_gfn_content_rect", None) is None and old != (w, h):
                    if (
                        isinstance(old, (list, tuple))
                        and len(old) == 2
                        and abs(w - old[0]) <= 2
                        and abs(h - old[1]) <= 2
                    ):
                        return
                    capture._size = (w, h)
                    logger.info(f"Updated GeForce NOW viewport size to {w}x{h}")

    def restore(self):
        if self.current and _evaluate(*self.current, REMOVE_CURSOR_JS):
            self.current = None

    def sync(self):
        from ok.device.capture_methods.browser import BrowserCaptureMethod

        cloud_compat.sync_browser_platform()
        sync_gfn_interaction()
        manager = og.device_manager
        preferred = manager.get_preferred_device() if manager else None
        capture = getattr(manager, "capture_method", None)
        is_browser_capture = (
            preferred
            and preferred.get("device") == "browser"
            and isinstance(capture, BrowserCaptureMethod)
        )
        if is_browser_capture:
            self._sync_gfn_viewport(capture, capture.page)
        is_gfn_page = (
            is_browser_capture
            and cloud_compat.is_geforce_now()
            and capture.page is not None
            and not capture.page.is_closed()
            and capture.loop.is_running()
        )
        enabled = is_gfn_page and _enabled(KEY_HIDE_CURSOR)
        page = capture.page if enabled else None
        if self.current and self.current != (capture, page):
            self.restore()
        if is_gfn_page:
            if enabled:
                self.current = (capture, page)
                stream_active = _evaluate_result(capture, page, SYNC_GFN_CURSOR_JS)
            else:
                stream_active = _evaluate_result(capture, capture.page, GFN_STREAM_ACTIVE_JS)
            if isinstance(stream_active, bool):
                note_gfn_stream_state(capture, stream_active)

    def watch(self, exit_event):
        try:
            while not exit_event.wait(0.5):
                try:
                    self.sync()
                except Exception as exc:
                    logger.debug(f"Cloud cursor sync failed: {exc}")
        finally:
            self.restore()


def monitor_cloud_cursor(exit_event):
    if exit_event is not None:
        threading.Thread(
            target=CloudCursor().watch,
            args=(exit_event,),
            name="CloudCursorWatch",
            daemon=True,
        ).start()
