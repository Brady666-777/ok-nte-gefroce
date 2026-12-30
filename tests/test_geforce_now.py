import asyncio
import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import cv2
import numpy as np
from ok import Box, TriggerTask, og
from ok.device.interaction_methods.browser import BrowserInteraction
from ok.task.exceptions import TaskDisabledException

from src import cloud_compat, cloud_input, gfn_mouse
from src.combat.CombatCheck import CombatCheck
from src.config import cloud_config_option, config
from src.interaction.NTEInteraction import NTEInteraction
from src.tasks.BaseNTETask import BaseNTETask
from src.tasks.mixin.OgMixin import OgMixin
from src.utils import game_filters as gf


class _SyncCapture:
    def __init__(self, page=None, hwnd=123, size=(1920, 1080), loop_running=True):
        self.page = page
        self.hwnd = hwnd
        self._size = size
        self.loop = SimpleNamespace(is_running=lambda: loop_running)
        self.swallow_error = False

    def run_in_loop(self, coro):
        try:
            return asyncio.run(coro)
        except Exception:
            if self.swallow_error:
                return None
            raise

    def get_viewport_rect(self):
        w, h = self._size
        return (0, 0, w, h)


class _FakePage:
    def __init__(self, states=None, locked_initial=False, relock=True, lose_lock_after_acquire=False):
        self.locked = locked_initial
        self.relock = relock
        self.lose_lock_after_acquire = lose_lock_after_acquire
        self.focused = True
        self.inner = [1920, 1080]
        self.origin = 100.0
        self.closed = False
        self.scripts = []
        self.mouse = SimpleNamespace(move=AsyncMock())
        self._session = SimpleNamespace(send=AsyncMock(return_value={}))
        self._states = list(states) if states is not None else None
        self._state_calls = 0

    def is_closed(self):
        return self.closed

    def on_lock_click(self):
        if self.relock:
            self.locked = True

    async def evaluate(self, script):
        self.scripts.append(script)
        if script == cloud_input.GFN_UNLOCK_JS:
            self.locked = False
            return None
        if script == "[window.innerWidth, window.innerHeight]":
            return list(self.inner)
        if script == cloud_input.GFN_POINTER_STATE_JS:
            self._state_calls += 1
            if self._states is not None:
                idx = min(self._state_calls - 1, len(self._states) - 1)
                return dict(self._states[idx])
            if self.lose_lock_after_acquire and self.locked and self._state_calls >= 4:
                self.locked = False
            return {
                "focused": self.focused,
                "locked": self.locked,
                "inner": list(self.inner),
                "origin": self.origin,
            }
        return True


class _FakeDriver:
    def __init__(self, on_first_left_up=None, fg=True):
        self.events = []
        self.cursor = (0, 0)
        self.is_fg = fg
        self._left_clicks = 0
        self._on_first_left_up = on_first_left_up

    def foreground(self, hwnd):
        return self.is_fg and bool(hwnd)

    def move_to(self, x, y):
        self.cursor = (x, y)
        self.events.append(("move_to", x, y))

    def move_relative(self, dx, dy):
        self.events.append(("move_relative", dx, dy))

    def wheel(self, delta):
        self.events.append(("wheel", delta))

    def position(self):
        return self.cursor

    def mouse(self, flags, dx=0, dy=0, data=0):
        self.events.append(("mouse", flags))
        if flags == gfn_mouse.BUTTONS["left"][1]:
            self._left_clicks += 1
            if self._left_clicks == 1 and self._on_first_left_up:
                self._on_first_left_up()


class TestCloudCompat(unittest.TestCase):
    def setUp(self):
        self.settings = dict(cloud_config_option.default_config)
        self.browser = deepcopy(config["browser"])
        self.global_config = SimpleNamespace(
            get_config=lambda key: self.settings if key == "Cloud Game" else {}
        )
        self.enterContext(
            patch.multiple(og, global_config=self.global_config, config={"browser": self.browser})
        )

    def test_defaults_and_config_registration(self):
        self.assertIn(cloud_config_option, config["global_configs"])
        self.assertEqual(cloud_config_option.default_config["Cloud Platform"], "Perfect World Cloud")
        self.assertEqual(config["browser"]["url"], "https://yh.wanmei.com/cloud/")
        self.assertEqual(cloud_compat.cloud_platform(), cloud_compat.PLATFORM_PW)
        self.assertFalse(cloud_compat.is_geforce_now())

    def test_apply_browser_settings_disable_clears_browser(self):
        self.settings["Enable Cloud Game"] = False
        cloud_compat.apply_browser_settings(self.browser)
        self.assertEqual(self.browser, {})

    def test_apply_browser_settings_switches_platform_and_resolution(self):
        self.settings["Cloud Platform"] = cloud_compat.PLATFORM_GFN
        self.settings["Screen Resolution"] = "2560x1440"
        cloud_compat.apply_browser_settings(self.browser)
        self.assertEqual(self.browser["url"], "https://play.geforcenow.com/")
        self.assertIn("GeForce NOW", self.browser["nick"])
        self.assertEqual(self.browser["resolution"], (2560, 1440))
        self.assertEqual(self.browser["capture"], "webrtc")
        self.assertEqual(self.browser["pointer_lock_mode"], "real")
        self.assertFalse(self.browser["fake_pointer_lock"])

        self.settings["Cloud Platform"] = cloud_compat.PLATFORM_PW
        cloud_compat.apply_browser_settings(self.browser)
        self.assertEqual(self.browser["url"], "https://yh.wanmei.com/cloud/")
        self.assertEqual(self.browser["nick"], config["browser"]["nick"])
        self.assertNotIn("capture", self.browser)
        self.assertNotIn("pointer_lock_mode", self.browser)
        self.assertNotIn("fake_pointer_lock", self.browser)

    def test_cloud_game_lang_mapping(self):
        self.assertEqual(cloud_compat.cloud_game_lang({"Cloud Game Language": "Simplified Chinese"}), "zh_CN")
        self.assertEqual(cloud_compat.cloud_game_lang({"Cloud Game Language": "Traditional Chinese"}), "zh_TW")
        self.assertEqual(cloud_compat.cloud_game_lang({"Cloud Game Language": "English"}), "en_US")
        self.assertEqual(cloud_compat.cloud_game_lang({"Cloud Game Language": "Unknown"}), "zh_CN")

    def test_sync_browser_platform_updates_live_and_deduplicates(self):
        manager = SimpleNamespace(update_browser_device=Mock())
        self.assertFalse(cloud_compat.sync_browser_platform(self.browser, manager))
        manager.update_browser_device.assert_not_called()

        self.settings["Cloud Platform"] = cloud_compat.PLATFORM_GFN
        self.assertTrue(cloud_compat.sync_browser_platform(self.browser, manager))
        self.assertEqual(self.browser["url"], "https://play.geforcenow.com/")
        self.assertEqual(self.browser["capture"], "webrtc")
        self.assertEqual(self.browser["pointer_lock_mode"], "real")
        self.assertFalse(self.browser["fake_pointer_lock"])
        manager.update_browser_device.assert_called_once()
        self.assertFalse(cloud_compat.sync_browser_platform(self.browser, manager))

        self.settings["Cloud Platform"] = cloud_compat.PLATFORM_PW
        self.assertTrue(cloud_compat.sync_browser_platform(self.browser, manager))
        self.assertEqual(self.browser["url"], "https://yh.wanmei.com/cloud/")
        self.assertNotIn("capture", self.browser)
        self.assertNotIn("pointer_lock_mode", self.browser)
        self.assertNotIn("fake_pointer_lock", self.browser)
        self.assertEqual(manager.update_browser_device.call_count, 2)


class TestGfnMouse(unittest.TestCase):
    def test_move_relative_and_wheel(self):
        win_input = object.__new__(gfn_mouse.WindowsCloudInput)
        win_input.send = Mock()

        win_input.move_relative(15, -8)
        event = win_input.send.call_args.args[0]
        self.assertEqual(event.type, 0)
        self.assertEqual(event.mi.dwFlags, gfn_mouse.MOUSEEVENTF_MOVE)
        self.assertEqual(event.mi.dx, 15)
        self.assertEqual(event.mi.dy, -8)

        win_input.wheel(-120)
        event = win_input.send.call_args.args[0]
        self.assertEqual(event.type, 0)
        self.assertEqual(event.mi.dwFlags, gfn_mouse.MOUSEEVENTF_WHEEL)
        self.assertEqual(event.mi.mouseData, (-120) & 0xFFFFFFFF)

    def test_screen_point_uses_viewport_rect_and_fallback(self):
        capture_with_getter = SimpleNamespace(hwnd=10, get_viewport_rect=lambda: (100, 50, 2020, 1130))
        with (
            patch.object(gfn_mouse.driver, "foreground", return_value=True),
            patch.object(gfn_mouse.driver, "physical_pixels"),
            patch("src.gfn_mouse.win32gui.WindowFromPoint", return_value=10),
        ):
            self.assertEqual(
                gfn_mouse.screen_point(capture_with_getter, (1920, 1080), (10, 20)),
                (110, 70),
            )

        capture_without_getter = SimpleNamespace(hwnd=10)

        def fake_enum(hwnd, callback, _):
            callback(20, None)
            return True

        with (
            patch.object(gfn_mouse.driver, "foreground", return_value=True),
            patch.object(gfn_mouse.driver, "physical_pixels"),
            patch("src.gfn_mouse.win32gui.EnumChildWindows", side_effect=fake_enum),
            patch("src.gfn_mouse.win32gui.IsWindowVisible", return_value=True),
            patch("src.gfn_mouse.win32gui.GetClassName", return_value="Chrome_RenderWidgetHostHWND"),
            patch("src.gfn_mouse.win32gui.GetClientRect", return_value=(0, 0, 1920, 1080)),
            patch("src.gfn_mouse.win32gui.ClientToScreen", return_value=(100, 50)),
            patch("src.gfn_mouse.win32gui.WindowFromPoint", return_value=20),
            patch("src.gfn_mouse.win32gui.IsChild", return_value=True),
        ):
            self.assertEqual(
                gfn_mouse.screen_point(capture_without_getter, (1920, 1080), (10, 20)),
                (110, 70),
            )


class TestGeForceNowBrowserInteraction(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("src.cloud_input.asyncio.sleep", new=AsyncMock()))
        self.enterContext(patch("src.cloud_input.time.sleep"))
        self.enterContext(
            patch("src.gfn_mouse.screen_point", side_effect=lambda cap, size, target: (target[0] + 10, target[1] + 20))
        )

    def _make_interaction(self, page, driver, **kwargs):
        capture = _SyncCapture(page=page)
        interaction = cloud_input.GeForceNowBrowserInteraction(capture, **kwargs)
        self.enterContext(patch.object(gfn_mouse, "driver", driver))
        return interaction

    def test_sync_gfn_interaction_swaps_by_platform(self):
        settings = {"Cloud Platform": cloud_compat.PLATFORM_GFN}
        global_config = SimpleNamespace(get_config=lambda key: settings if key == "Cloud Game" else {})
        capture = _SyncCapture()
        manager = SimpleNamespace(interaction=BrowserInteraction(capture), capture_method=capture)
        with patch.object(og, "global_config", global_config):
            self.assertTrue(cloud_input.sync_gfn_interaction(manager))
            self.assertIsInstance(manager.interaction, cloud_input.GeForceNowBrowserInteraction)
            self.assertFalse(cloud_input.sync_gfn_interaction(manager))

            settings["Cloud Platform"] = cloud_compat.PLATFORM_PW
            self.assertTrue(cloud_input.sync_gfn_interaction(manager))
            self.assertIs(type(manager.interaction), BrowserInteraction)

            manager.interaction = object()
            self.assertFalse(cloud_input.sync_gfn_interaction(manager))

    def test_locked_coordinate_click_unlocks_moves_acquires_and_clicks(self):
        page = _FakePage(locked_initial=True, relock=True)
        driver = _FakeDriver(on_first_left_up=page.on_lock_click)
        interaction = self._make_interaction(page, driver)

        interaction.click(100, 200)

        self.assertEqual(page.scripts.count(cloud_input.GFN_UNLOCK_JS), 1)
        left_down, left_up, _ = gfn_mouse.BUTTONS["left"]
        self.assertEqual(
            driver.events,
            [
                ("move_to", 110, 220),
                ("mouse", left_down),
                ("mouse", left_up),
                ("mouse", left_down),
                ("mouse", left_up),
            ],
        )

    def test_right_click_acquires_with_left_then_delivers_right(self):
        page = _FakePage(locked_initial=False, relock=True)
        driver = _FakeDriver(on_first_left_up=page.on_lock_click)
        interaction = self._make_interaction(page, driver)

        interaction.click(50, 60, key="right")

        left_down, left_up, _ = gfn_mouse.BUTTONS["left"]
        right_down, right_up, _ = gfn_mouse.BUTTONS["right"]
        self.assertEqual(
            driver.events,
            [
                ("move_to", 60, 80),
                ("mouse", left_down),
                ("mouse", left_up),
                ("mouse", right_down),
                ("mouse", right_up),
            ],
        )

    def test_html_overlay_no_double_click_for_left_and_sends_right(self):
        page = _FakePage(locked_initial=False, relock=False)
        driver = _FakeDriver(on_first_left_up=page.on_lock_click)
        interaction = self._make_interaction(page, driver)
        left_down, left_up, _ = gfn_mouse.BUTTONS["left"]
        right_down, right_up, _ = gfn_mouse.BUTTONS["right"]

        interaction.click(10, 20, key="left")
        self.assertEqual(
            driver.events,
            [("move_to", 20, 40), ("mouse", left_down), ("mouse", left_up)],
        )

        driver.events.clear()
        driver._left_clicks = 0
        interaction.click(10, 20, key="right")
        self.assertEqual(
            driver.events,
            [
                ("move_to", 20, 40),
                ("mouse", left_down),
                ("mouse", left_up),
                ("mouse", right_down),
                ("mouse", right_up),
            ],
        )

    def test_focus_or_lock_loss_after_acquire_cancels_second_click(self):
        page = _FakePage(locked_initial=False, relock=True, lose_lock_after_acquire=True)
        driver = _FakeDriver(on_first_left_up=page.on_lock_click)
        interaction = self._make_interaction(page, driver, max_transient_retries=0)
        with self.assertRaises(RuntimeError):
            interaction.click(100, 200)
        left_down, left_up, _ = gfn_mouse.BUTTONS["left"]
        self.assertEqual(driver.events, [("move_to", 110, 220), ("mouse", left_down), ("mouse", left_up)])

    def test_focus_loss_waits_and_retries_until_foreground_returns(self):
        page = _FakePage(locked_initial=False, relock=True)
        driver = _FakeDriver(on_first_left_up=page.on_lock_click, fg=False)
        interaction = self._make_interaction(page, driver)
        calls = 0

        def flip_fg(hwnd):
            nonlocal calls
            calls += 1
            if calls >= 3:
                driver.is_fg = True
            return driver.is_fg and bool(hwnd)

        driver.foreground = flip_fg
        interaction.click(100, 200)
        self.assertGreaterEqual(calls, 3)
        left_down, left_up, _ = gfn_mouse.BUTTONS["left"]
        self.assertEqual(
            driver.events,
            [
                ("move_to", 110, 220),
                ("mouse", left_down),
                ("mouse", left_up),
                ("mouse", left_down),
                ("mouse", left_up),
            ],
        )

    def test_unfocused_page_waits_and_retries_until_focused(self):
        states = [
            {"focused": False, "locked": False, "inner": [1920, 1080], "origin": 100.0},
            {"focused": True, "locked": False, "inner": [1920, 1080], "origin": 100.0},
            {"focused": True, "locked": False, "inner": [1920, 1080], "origin": 100.0},
            {"focused": True, "locked": True, "inner": [1920, 1080], "origin": 100.0},
            {"focused": True, "locked": True, "inner": [1920, 1080], "origin": 100.0},
        ]
        page = _FakePage(states=states, locked_initial=False, relock=True)
        driver = _FakeDriver(on_first_left_up=page.on_lock_click)
        interaction = self._make_interaction(page, driver)

        interaction.click(100, 200)
        self.assertGreaterEqual(page._state_calls, 2)
        left_down, left_up, _ = gfn_mouse.BUTTONS["left"]
        self.assertEqual(
            driver.events,
            [
                ("move_to", 110, 220),
                ("mouse", left_down),
                ("mouse", left_up),
                ("mouse", left_down),
                ("mouse", left_up),
            ],
        )

    def test_transient_cursor_move_retries_and_succeeds(self):
        page = _FakePage(locked_initial=False, relock=True)
        driver = _FakeDriver(on_first_left_up=page.on_lock_click)
        interaction = self._make_interaction(page, driver, max_transient_retries=2)
        pos_calls = 0

        def flaky_pos():
            nonlocal pos_calls
            pos_calls += 1
            if pos_calls == 1:
                return (999, 999)
            return driver.cursor

        driver.position = flaky_pos
        interaction.click(100, 200)
        self.assertEqual(pos_calls, 2)
        left_down, left_up, _ = gfn_mouse.BUTTONS["left"]
        self.assertEqual(driver.events[-2:], [("mouse", left_down), ("mouse", left_up)])

        # Exhausting max_transient_retries raises RuntimeError.
        driver.events.clear()
        driver.position = lambda: (999, 999)
        with self.assertRaises(RuntimeError):
            interaction.click(100, 200)

    def test_fatal_out_of_bounds_or_closed_page_does_not_retry(self):
        page = _FakePage(locked_initial=False, relock=True)
        driver = _FakeDriver()
        interaction = self._make_interaction(page, driver, max_transient_retries=3)
        with self.assertRaises(ValueError):
            interaction.click(9999, 9999)
        self.assertEqual(driver.events, [])

        page.closed = True
        with self.assertRaises(RuntimeError):
            interaction.click(100, 200)
        self.assertEqual(driver.events, [])

    def test_focus_wait_aborts_on_task_disabled_and_trigger_yields_to_onetime(self):
        page = _FakePage(locked_initial=False, relock=True)
        driver = _FakeDriver(fg=False)
        interaction = self._make_interaction(page, driver)

        disabled_executor = SimpleNamespace(
            exit_event=SimpleNamespace(is_set=lambda: False, wait=lambda _: False),
            check_enabled=Mock(side_effect=TaskDisabledException()),
            current_task=None,
            onetime_tasks=[],
        )
        with patch.object(og, "executor", disabled_executor, create=True):
            with self.assertRaises(TaskDisabledException):
                interaction.click(100, 200)
        disabled_executor.check_enabled.assert_called_once_with(check_pause=False)

        trigger_task = object.__new__(TriggerTask)
        onetime_task = SimpleNamespace(enabled=True)
        yield_executor = SimpleNamespace(
            exit_event=SimpleNamespace(is_set=lambda: False, wait=lambda _: False),
            check_enabled=Mock(),
            current_task=trigger_task,
            onetime_tasks=[onetime_task],
        )
        with patch.object(og, "executor", yield_executor, create=True):
            with self.assertRaises(TaskDisabledException):
                interaction.click(100, 200)

    def test_send_key_waits_for_foreground_while_send_key_up_stays_unguarded(self):
        page = _FakePage(locked_initial=False, relock=True)
        driver = _FakeDriver(fg=False)
        interaction = self._make_interaction(page, driver)
        calls = 0

        def flip_fg(hwnd):
            nonlocal calls
            calls += 1
            if calls >= 2:
                driver.is_fg = True
            return driver.is_fg and bool(hwnd)

        driver.foreground = flip_fg
        with (
            patch.object(BrowserInteraction, "send_key") as super_send_key,
            patch.object(BrowserInteraction, "send_key_up") as super_send_key_up,
        ):
            interaction.send_key("w", down_time=0.05)
            super_send_key.assert_called_once_with("w", down_time=0.05)
            self.assertGreaterEqual(calls, 2)

            driver.is_fg = False
            driver.foreground = lambda hwnd: False
            interaction.send_key_up("w")
            super_send_key_up.assert_called_once_with("w")

    def test_in_place_click_mouse_down_and_mouse_up(self):
        page = _FakePage(locked_initial=True, relock=True)
        driver = _FakeDriver()
        interaction = self._make_interaction(page, driver)
        left_down, left_up, _ = gfn_mouse.BUTTONS["left"]

        interaction.click(-1, -1)
        self.assertEqual(page.scripts.count(cloud_input.GFN_UNLOCK_JS), 0)
        self.assertEqual(driver.events, [("mouse", left_down), ("mouse", left_up)])

        driver.events.clear()
        interaction.mouse_down(-1, -1)
        driver.is_fg = False
        interaction.mouse_up()
        self.assertEqual(driver.events, [("mouse", left_down), ("mouse", left_up)])

    def test_scroll_with_and_without_coords(self):
        page = _FakePage(locked_initial=False, relock=True)
        driver = _FakeDriver(on_first_left_up=page.on_lock_click)
        interaction = self._make_interaction(page, driver)

        interaction.scroll(100, 200, -3)
        self.assertEqual(
            [e for e in driver.events if e[0] == "wheel"],
            [("wheel", -120), ("wheel", -120), ("wheel", -120)],
        )

        driver.events.clear()
        interaction.scroll(-1, -1, 2)
        self.assertEqual(driver.events, [("wheel", 120), ("wheel", 120)])

    def test_swipe_uses_relative_deltas_and_releases_on_lock_drop(self):
        page = _FakePage(locked_initial=False, relock=True)
        driver = _FakeDriver(on_first_left_up=page.on_lock_click)
        interaction = self._make_interaction(page, driver)
        left_down, left_up, _ = gfn_mouse.BUTTONS["left"]

        interaction.swipe(100, 100, 220, 160, 100)
        rel_moves = [(dx, dy) for kind, dx, dy in [e if len(e) == 3 else (e[0], 0, 0) for e in driver.events] if kind == "move_relative"]
        self.assertTrue(rel_moves)
        self.assertEqual(sum(dx for dx, _ in rel_moves), 120)
        self.assertEqual(sum(dy for _, dy in rel_moves), 60)
        self.assertEqual(driver.events[-1], ("mouse", left_up))

        # Now drop lock mid-swipe and ensure left button is released in finally.
        page2 = _FakePage(locked_initial=False, relock=True)
        driver2 = _FakeDriver(on_first_left_up=page2.on_lock_click)
        interaction2 = self._make_interaction(page2, driver2, max_transient_retries=0)

        def drop_lock_on_move(dx, dy):
            driver2.events.append(("move_relative", dx, dy))
            page2.locked = False

        driver2.move_relative = drop_lock_on_move
        with self.assertRaises(RuntimeError):
            interaction2.swipe(100, 100, 220, 160, 100)
        self.assertEqual(driver2.events[-1], ("mouse", left_up))
        self.assertIn(("mouse", left_down), driver2.events)


class TestCloudCursorViewport(unittest.TestCase):
    def test_clears_override_once_ignores_jitter_updates_resize(self):
        settings = {"Cloud Platform": cloud_compat.PLATFORM_GFN}
        global_config = SimpleNamespace(get_config=lambda key: settings if key == "Cloud Game" else {})
        page = _FakePage()
        capture = _SyncCapture(page=page, hwnd=42, size=(2560, 1440))
        cursor = cloud_input.CloudCursor()

        with patch.object(og, "global_config", global_config):
            page.inner = [2560, 1439]
            cursor._sync_gfn_viewport(capture, page)
            self.assertEqual(page._session.send.await_count, 1)
            page._session.send.assert_awaited_with("Emulation.clearDeviceMetricsOverride")
            self.assertEqual(capture._size, (2560, 1440))

            page.inner = [1920, 1080]
            cursor._sync_gfn_viewport(capture, page)
            self.assertEqual(page._session.send.await_count, 1)
            self.assertEqual(capture._size, (1920, 1080))


class TestTaskIntegration(unittest.TestCase):
    def test_base_task_click_move_defaults(self):
        gfn_interaction = cloud_input.GeForceNowBrowserInteraction(_SyncCapture())
        nte_interaction = object.__new__(NTEInteraction)

        task = object.__new__(BaseNTETask)
        task._executor = SimpleNamespace(interaction=gfn_interaction)

        with patch("ok.task.task.BaseTask.click") as super_click:
            task.click(100, 200)
            self.assertTrue(super_click.call_args.kwargs["move"])
            self.assertFalse(super_click.call_args.kwargs["move_back"])

            task.click(Box(10, 20, 30, 40))
            self.assertTrue(super_click.call_args.kwargs["move"])
            self.assertFalse(super_click.call_args.kwargs["move_back"])

            task.click(-1, -1)
            self.assertFalse(super_click.call_args.kwargs["move"])
            self.assertFalse(super_click.call_args.kwargs["move_back"])

        task._executor = SimpleNamespace(interaction=nte_interaction)
        with patch("ok.task.task.BaseTask.click") as super_click:
            task.click(100, 200)
            self.assertFalse(super_click.call_args.kwargs["move"])
            self.assertFalse(super_click.call_args.kwargs["move_back"])

    def test_move_mouse_relative_gfn(self):
        capture = _SyncCapture(page=_FakePage(), hwnd=99)
        task = object.__new__(BaseNTETask)
        task._executor = SimpleNamespace(
            interaction=cloud_input.GeForceNowBrowserInteraction(capture, focus_wait_timeout=0)
        )
        driver = _FakeDriver(fg=True)
        with (
            patch("src.cloud_input.time.sleep"),
            patch.object(gfn_mouse, "driver", driver),
        ):
            task.move_mouse_relative(12, -5)
            self.assertEqual(driver.events, [("move_relative", 12, -5)])
            driver.is_fg = False
            with self.assertRaises(RuntimeError):
                task.move_mouse_relative(1, 2)

            # With retrying enabled, waiting resumes once foreground returns.
            task._executor.interaction.focus_wait_timeout = None
            calls = 0

            def flip_fg(hwnd):
                nonlocal calls
                calls += 1
                if calls >= 2:
                    driver.is_fg = True
                return driver.is_fg and bool(hwnd)

            driver.foreground = flip_fg
            driver.events.clear()
            task.move_mouse_relative(3, 4)
            self.assertEqual(driver.events, [("move_relative", 3, 4)])

    def test_og_mixin_is_foreground_browser_and_native(self):
        task = object.__new__(OgMixin)
        task.is_browser = Mock(return_value=True)
        capture = _SyncCapture(hwnd=77)
        driver = _FakeDriver(fg=True)
        with (
            patch.object(og, "device_manager", SimpleNamespace(capture_method=capture), create=True),
            patch.object(gfn_mouse, "driver", driver),
        ):
            self.assertTrue(task.is_foreground())
            driver.is_fg = False
            self.assertFalse(task.is_foreground())
            capture.hwnd = 0
            self.assertFalse(task.is_foreground())

        task.is_browser = Mock(return_value=False)
        hwnd = SimpleNamespace(is_foreground=Mock(return_value=True))
        with patch.object(OgMixin, "hwnd", new=hwnd):
            self.assertTrue(task.is_foreground())
            hwnd.is_foreground.assert_called_once()


class TestGfnCombatDetection(unittest.TestCase):
    def _make_combat_check(self, frame, is_browser=True):
        task = object.__new__(CombatCheck)
        task.is_browser = Mock(return_value=is_browser)
        task.height_of_screen = lambda ratio: int(round(ratio * frame.shape[0]))
        task.width_of_screen = lambda ratio: int(round(ratio * frame.shape[1]))
        task.box_of_screen = lambda x1, y1, x2, y2, name="": Box(
            int(x1 * frame.shape[1]),
            int(y1 * frame.shape[0]),
            int((x2 - x1) * frame.shape[1]),
            int((y2 - y1) * frame.shape[0]),
            name=name,
        )
        task.draw_boxes = Mock()
        task._frame = frame
        task._executor = SimpleNamespace(
            method=SimpleNamespace(width=frame.shape[1], height=frame.shape[0])
        )
        return task

    def test_is_geforce_now_stream_requires_browser_and_gfn_platform(self):
        task = object.__new__(CombatCheck)
        task.is_browser = Mock(return_value=True)
        with patch.object(cloud_compat, "is_geforce_now", return_value=True):
            self.assertTrue(task._is_geforce_now_stream())
        with patch.object(cloud_compat, "is_geforce_now", return_value=False):
            self.assertFalse(task._is_geforce_now_stream())

        task.is_browser = Mock(return_value=False)
        with patch.object(cloud_compat, "is_geforce_now", return_value=True):
            self.assertFalse(task._is_geforce_now_stream())

    def test_isolate_lv_to_white_cloud_handles_webrtc_bleed_and_hue_wrap(self):
        def bgr_from_hsv(h, s, v):
            return cv2.cvtColor(np.uint8([[[h, s, v]]]), cv2.COLOR_HSV2BGR)[0, 0]

        bleed_white = np.full((16, 16, 3), bgr_from_hsv(20, 35, 245), dtype=np.uint8)
        wrapped_red = np.full((16, 16, 3), bgr_from_hsv(179, 230, 224), dtype=np.uint8)

        self.assertEqual(cv2.countNonZero(gf.isolate_lv_to_white(bleed_white)), 0)
        self.assertEqual(cv2.countNonZero(gf.isolate_lv_to_white(wrapped_red)), 0)
        self.assertGreater(cv2.countNonZero(gf.isolate_lv_to_white_cloud(bleed_white)), 0)
        self.assertGreater(cv2.countNonZero(gf.isolate_lv_to_white_cloud(wrapped_red)), 0)

    def test_find_lv_selects_cloud_filter_only_for_gfn_stream(self):
        frame = np.zeros((1440, 2560, 3), dtype=np.uint8)
        task = self._make_combat_check(frame)
        task._get_lv_template_features = Mock(return_value=SimpleNamespace())

        with (
            patch.object(task, "_is_geforce_now_stream", return_value=True),
            patch.object(gf, "isolate_lv_to_white_cloud", return_value=np.zeros((1008, 1927), dtype=np.uint8)) as cloud_fn,
            patch.object(gf, "isolate_lv_to_white", return_value=np.zeros((1008, 1927), dtype=np.uint8)) as local_fn,
        ):
            self.assertEqual(task.find_lv(frame=frame), [])
            cloud_fn.assert_called_once()
            local_fn.assert_not_called()

        with (
            patch.object(task, "_is_geforce_now_stream", return_value=False),
            patch.object(gf, "isolate_lv_to_white_cloud", return_value=np.zeros((1008, 1927), dtype=np.uint8)) as cloud_fn,
            patch.object(gf, "isolate_lv_to_white", return_value=np.zeros((1008, 1927), dtype=np.uint8)) as local_fn,
        ):
            self.assertEqual(task.find_lv(frame=frame), [])
            local_fn.assert_called_once()
            cloud_fn.assert_not_called()

    def test_find_red_health_bar_gfn_shifted_bar_and_no_false_positive(self):
        # Orange arena background (BGR for RGB ~(191, 117, 80)).
        orange_frame = np.full((1440, 2560, 3), (80, 117, 191), dtype=np.uint8)
        shifted_frame = orange_frame.copy()
        # WebRTC BT.709->BT.601 shifted red bar: RGB (204, 28, 42) -> BGR (42, 28, 204), 140x6.
        shifted_frame[560:566, 750:890] = (42, 28, 204)

        task_shifted = self._make_combat_check(shifted_frame)
        with (
            patch.object(CombatCheck, "frame", new_callable=lambda: property(lambda self: self._frame)),
            patch.object(task_shifted, "_is_geforce_now_stream", return_value=True),
        ):
            self.assertTrue(task_shifted._find_red_health_bar())

        with (
            patch.object(CombatCheck, "frame", new_callable=lambda: property(lambda self: self._frame)),
            patch.object(task_shifted, "_is_geforce_now_stream", return_value=False),
        ):
            self.assertFalse(task_shifted._find_red_health_bar())

        task_orange = self._make_combat_check(orange_frame)
        with (
            patch.object(CombatCheck, "frame", new_callable=lambda: property(lambda self: self._frame)),
            patch.object(task_orange, "_is_geforce_now_stream", return_value=True),
        ):
            self.assertFalse(task_orange._find_red_health_bar())


if __name__ == "__main__":
    unittest.main()
