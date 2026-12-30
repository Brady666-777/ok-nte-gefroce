import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import cv2
import numpy as np
from ok import Box, CannotFindException

from src.tasks.onetime.DSDFarmTask import DSDFarmTask


class TestDSDAutoNavigate(unittest.TestCase):
    def _make_task(self, *, auto_navigate=False, location_index=2):
        task = object.__new__(DSDFarmTask)
        task.locations = [
            "巧克力火山-底层最左边的篝火",
            "赤龙古堡-龙之高塔室外篝火",
            "赤龙古堡-残丝长巷篝火",
        ]
        task.config = {
            DSDFarmTask.CONF_AUTO_NAVIGATE: auto_navigate,
            DSDFarmTask.CONF_LOCATION: task.locations[location_index],
        }
        task.do_teleport_on_spot = False
        task.log_warning = Mock()
        task.log_info = Mock()
        task.sleep = Mock()
        return task

    def test_auto_navigate_defaults_false_and_do_run_hooks_before_zoom(self):
        events = []
        task = self._make_task(auto_navigate=False)
        task.prepare_to_target_location = Mock(side_effect=lambda: events.append("prepare"))
        task.deside_map_zoom = Mock(side_effect=lambda: events.append("zoom"))
        task.start_rounds = Mock(side_effect=lambda: events.append("start"))
        task.begin_round = Mock(return_value=False)
        task.finish_rounds = Mock(side_effect=lambda: events.append("finish"))

        task.do_run()
        self.assertEqual(events, ["zoom", "start", "finish"])

        events.clear()
        task.config[DSDFarmTask.CONF_AUTO_NAVIGATE] = True
        task.do_run()
        self.assertEqual(events, ["prepare", "zoom", "start", "finish"])

    def test_prepare_skips_unsupported_locations_with_warning(self):
        task = self._make_task(auto_navigate=True, location_index=0)
        task._navigate_to_silken_alley = Mock()

        task.prepare_to_target_location()
        task.log_warning.assert_called_once()
        task._navigate_to_silken_alley.assert_not_called()

        task.config[DSDFarmTask.CONF_LOCATION] = task.locations[2]
        task.prepare_to_target_location()
        task._navigate_to_silken_alley.assert_called_once_with()

    def test_find_red_dragon_castle_portal_hsv_and_fallback(self):
        frame = np.full((600, 400, 3), (80, 120, 80), dtype=np.uint8)
        label = Box(173, 71, 164, 38, name="赤龙古堡")

        # Distractor brown road (low saturation) and yellow player arrow
        frame[510:560, 110:180] = (120, 160, 200)
        frame[450:500, 190:230] = (100, 220, 240)

        # Vivid orange diamond corners around (132, 390) in BGR (H~13, S>140, V>110)
        orange_bgr = cv2.cvtColor(np.uint8([[[13, 210, 200]]]), cv2.COLOR_HSV2BGR)[0, 0].tolist()
        for dx, dy in ((-14, 0), (14, 0), (0, -14), (0, 14)):
            cv2.circle(frame, (132 + dx, 390 + dy), 5, orange_bgr, -1)

        px, py = DSDFarmTask._find_red_dragon_castle_portal(frame, label)
        self.assertLessEqual(abs(px - 132), 3)
        self.assertLessEqual(abs(py - 390), 3)

        # Fallback when no vivid-orange pixels exist
        blank = np.full((600, 400, 3), (80, 120, 80), dtype=np.uint8)
        fx, fy = DSDFarmTask._find_red_dragon_castle_portal(blank, label)
        self.assertEqual(fx, round(label.x + label.width * 0.5 - label.width * 0.75))
        self.assertEqual(fy, round(label.y + label.height * 0.5 + label.height * 7.9))

    def test_select_silken_alley_bonfire_picks_indoor_pink_above_label(self):
        frame = np.full((1200, 1450, 3), 60, dtype=np.uint8)
        indoor = Box(757, 1013, 32, 28, name="indoor")
        upper_gray = Box(1015, 567, 32, 28, name="gray")
        bottom_left = Box(450, 1148, 32, 28, name="bottom_left")
        label = Box(920, 1142, 164, 37, name="残丝长巷")

        # Pink lit bonfires (BGR: R>170, R-G>25)
        frame[1013:1041, 757:789] = (170, 120, 210)
        frame[1148:1176, 450:482] = (170, 120, 210)
        # Gray unlit bonfire
        frame[567:595, 1015:1047] = (90, 90, 90)

        self.assertTrue(DSDFarmTask._is_lit_bonfire(frame, indoor))
        self.assertTrue(DSDFarmTask._is_lit_bonfire(frame, bottom_left))
        self.assertFalse(DSDFarmTask._is_lit_bonfire(frame, upper_gray))

        selected = DSDFarmTask._select_silken_alley_bonfire(
            frame, [upper_gray, bottom_left, indoor], label
        )
        self.assertIs(selected, indoor)

        # Only unlit bonfire returns None
        self.assertIsNone(DSDFarmTask._select_silken_alley_bonfire(frame, [upper_gray], label))

    def test_navigate_order_and_key_release_on_failure(self):
        order = []
        task = self._make_task(auto_navigate=True, location_index=2)
        for name in (
            "_open_999nights_event_and_teleport",
            "_enter_valen_continent_from_apartment",
            "_teleport_to_red_dragon_castle_entrance",
            "_enter_red_dragon_castle",
            "_teleport_to_silken_alley_bonfire",
        ):
            setattr(task, name, Mock(side_effect=lambda n=name: order.append(n)))

        task._navigate_to_silken_alley()
        self.assertEqual(
            order,
            [
                "_open_999nights_event_and_teleport",
                "_enter_valen_continent_from_apartment",
                "_teleport_to_red_dragon_castle_entrance",
                "_enter_red_dragon_castle",
                "_teleport_to_silken_alley_bonfire",
            ],
        )

        # Verify keys are released even when wait_until raises in apartment and castle steps
        apt_task = self._make_task()
        apt_task.middle_click = Mock()
        apt_task.send_key_down = Mock()
        apt_task.send_key_up = Mock()
        apt_task.find_interac = Mock(return_value=[])
        apt_task.wait_until = Mock(side_effect=CannotFindException("missing"))
        with self.assertRaises(CannotFindException):
            apt_task._enter_valen_continent_from_apartment()
        self.assertEqual(
            apt_task.send_key_down.call_args_list,
            [call("w"), call("d")],
        )
        self.assertEqual(
            apt_task.send_key_up.call_args_list,
            [call("w"), call("d")],
        )

        castle_task = self._make_task()
        castle_task.middle_click = Mock()
        castle_task.send_key_down = Mock()
        castle_task.send_key_up = Mock()
        castle_task.wait_until = Mock(return_value=None)
        with self.assertRaises(CannotFindException):
            castle_task._enter_red_dragon_castle()
        castle_task.send_key_down.assert_called_once_with("w")
        castle_task.send_key_up.assert_called_once_with("w")

    def test_default_config_sets_auto_navigate_false(self):
        with patch("src.tasks.onetime.DSDFarmTask.DSDFarmTask.add_rounds_config"):
            # Inspect class attribute and __init__ defaults via a minimal fake executor
            task = DSDFarmTask.__new__(DSDFarmTask)
            task.default_config = {}
            task.config_description = {}
            task.config_type = {}
            task.combat_detect_policy = SimpleNamespace(miss_required=0, uncertain_seconds=0)
            with patch("src.combat.BaseCombatTask.BaseCombatTask.__init__", return_value=None):
                DSDFarmTask.__init__(task)
        self.assertIn(DSDFarmTask.CONF_AUTO_NAVIGATE, task.default_config)
        self.assertFalse(task.default_config[DSDFarmTask.CONF_AUTO_NAVIGATE])
        self.assertIn(DSDFarmTask.CONF_AUTO_NAVIGATE, task.config_description)


if __name__ == "__main__":
    unittest.main()
