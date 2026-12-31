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

        # Only unlit bonfire or outdoor bonfire below/left of label returns None
        self.assertIsNone(DSDFarmTask._select_silken_alley_bonfire(frame, [upper_gray], label))
        self.assertIsNone(DSDFarmTask._select_silken_alley_bonfire(frame, [bottom_left], label))

    def test_player_arrow_at_silken_alley_bonfire_closes_map_without_teleport(self):
        frame = np.full((767, 1552, 3), 60, dtype=np.uint8)
        label = Box(894, 390, 164, 37, name="残丝长巷")
        yellow_bgr = cv2.cvtColor(np.uint8([[[26, 170, 240]]]), cv2.COLOR_HSV2BGR)[0, 0].tolist()

        # Arrow at wrong outdoor left bonfire (439, 411) should not match indoor bonfire.
        outside_frame = frame.copy()
        cv2.circle(outside_frame, (439, 411), 12, yellow_bgr, -1)
        self.assertFalse(DSDFarmTask._is_player_at_silken_alley_bonfire(outside_frame, label))

        # Arrow at indoor bonfire (748, 268) should match and close map without teleporting.
        cv2.circle(frame, (748, 268), 12, yellow_bgr, -1)
        self.assertTrue(DSDFarmTask._is_player_at_silken_alley_bonfire(frame, label))

        task = self._make_task()
        task.ocr = Mock(return_value=[label])
        task.is_in_team = Mock(return_value=True)
        task.wait_until = Mock(return_value=True)
        task.find_feature = Mock()
        task.operate_click = Mock()
        task.click_traval_button = Mock()
        task.open_map = Mock()

        with patch.object(DSDFarmTask, "frame", new_callable=lambda: property(lambda _self: frame)):
            task._teleport_to_silken_alley_bonfire(map_already_open=True)

        task.open_map.assert_not_called()
        task.find_feature.assert_not_called()
        task.operate_click.assert_not_called()
        task.click_traval_button.assert_not_called()
        task.wait_until.assert_called_once()
        self.assertIs(task.wait_until.call_args.args[0], task.is_in_team)

    def test_navigate_order_and_key_release_on_failure(self):
        order = []
        task = self._make_task(auto_navigate=True, location_index=2)
        task._is_in_999nights_world = Mock(return_value=False)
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

    def test_enter_valen_continent_matches_wolun_button_text(self):
        task = self._make_task()
        btn_box = Box(1500, 860, 260, 60, name="进入沃伦大陆")
        search_box = Box(1248, 756, 672, 270, name="wolun_area")
        task.middle_click = Mock()
        task.send_key_down = Mock()
        task.send_key_up = Mock()
        task.find_interac = Mock(return_value=[Box(1, 2, 3, 4)])
        task.wait_until = Mock(return_value=True)
        task.box_of_screen = Mock(return_value=search_box)
        task.wait_ocr = Mock(return_value=[btn_box])
        task.operate_click = Mock()
        task.wait_in_team = Mock()

        task._enter_valen_continent_from_apartment()

        task.box_of_screen.assert_called_once_with(0.65, 0.70, 1.0, 0.95)
        call_kwargs = task.wait_ocr.call_args.kwargs
        self.assertIs(call_kwargs["box"], search_box)
        self.assertRegex("进入沃伦大陆", call_kwargs["match"])
        self.assertRegex("沃伦大陆", call_kwargs["match"])
        task.operate_click.assert_called_once_with(btn_box, after_sleep=1)
        task.wait_in_team.assert_called_once_with(time_out=60, settle_time=1)

    def test_already_in_red_dragon_castle_skips_entrance_and_reuses_open_map(self):
        task = self._make_task()
        title_box = Box(0, 0, 422, 173, name="map_title_banner")
        task.wait_until = Mock(return_value=True)
        task.box_of_screen = Mock(return_value=title_box)
        task.ocr = Mock(return_value=[Box(60, 60, 120, 40, name="赤龙古堡")])
        task.wait_ocr = Mock()
        task.operate_click = Mock()

        need_enter = task._teleport_to_red_dragon_castle_entrance()

        self.assertFalse(need_enter)
        task.box_of_screen.assert_called_once_with(0.0, 0.0, 0.22, 0.16, name="map_title_banner")
        task.wait_ocr.assert_not_called()
        task.operate_click.assert_not_called()

        nav_task = self._make_task()
        nav_task._is_in_999nights_world = Mock(return_value=False)
        nav_task._open_999nights_event_and_teleport = Mock()
        nav_task._enter_valen_continent_from_apartment = Mock()
        nav_task._teleport_to_red_dragon_castle_entrance = Mock(return_value=False)
        nav_task._enter_red_dragon_castle = Mock()
        nav_task._teleport_to_silken_alley_bonfire = Mock()

        nav_task._navigate_to_silken_alley()

        nav_task._enter_red_dragon_castle.assert_not_called()
        nav_task._teleport_to_silken_alley_bonfire.assert_called_once_with(map_already_open=True)

    def test_already_in_999nights_world_skips_f4_and_apartment(self):
        task = self._make_task()
        exp_box = Box(633, 1031, 173, 49, name="dsd_exp_bar")
        task.box_of_screen = Mock(return_value=exp_box)
        task.ocr = Mock(return_value=[Box(676, 1042, 40, 20, name="EXP")])
        self.assertTrue(task._is_in_999nights_world())
        task.box_of_screen.assert_called_once_with(0.33, 0.955, 0.42, 1.0, name="dsd_exp_bar")
        ocr_kwargs = task.ocr.call_args.kwargs
        self.assertIs(ocr_kwargs["box"], exp_box)
        self.assertRegex("EXP", ocr_kwargs["match"])

        task.ocr = Mock(return_value=[])
        self.assertFalse(task._is_in_999nights_world())

        nav_task = self._make_task()
        nav_task._is_in_999nights_world = Mock(return_value=True)
        nav_task._open_999nights_event_and_teleport = Mock()
        nav_task._enter_valen_continent_from_apartment = Mock()
        nav_task._teleport_to_red_dragon_castle_entrance = Mock(return_value=False)
        nav_task._enter_red_dragon_castle = Mock()
        nav_task._teleport_to_silken_alley_bonfire = Mock()

        nav_task._navigate_to_silken_alley()

        nav_task._open_999nights_event_and_teleport.assert_not_called()
        nav_task._enter_valen_continent_from_apartment.assert_not_called()
        nav_task._enter_red_dragon_castle.assert_not_called()
        nav_task._teleport_to_silken_alley_bonfire.assert_called_once_with(map_already_open=True)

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
