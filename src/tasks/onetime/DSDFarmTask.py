import re

import cv2
import numpy as np
from ok import CannotFindException, TaskDisabledException

from src.combat.BaseCombatTask import BaseCombatTask
from src.Labels import Labels
from src.tasks.BaseNTETask import Box
from src.tasks.mixin.DSDUIOffsetMixin import DSDUIOffsetMixin
from src.tasks.NTEOneTimeTask import NTEOneTimeTask
from src.ui.icons import task_icon
from src.utils import html_format as html

INST = html.join(
    html.line(
        "手动传送到目标篝火后, "
        f"{html.inline('不要转动视角', '#FF5555', bold=True)}, 直接开始任务。",
    ),
    html.gap(),
    html.line("巧克力火山-底层最左边的篝火", bold=True),
    html.line("火山有两层, 请选择<b>底层</b>地图最左边的篝火。", indent=1),
    html.line("这个篝火只有二周目以后才能到达, 推荐在这里刷到 100 级。", indent=1),
    html.line('<a href="https://b23.tv/qsEVcDO">跟跑视频</a>', indent=1),
    html.gap(),
    html.line("赤龙古堡-龙之高塔室外篝火", bold=True),
    html.line("龙之高塔只有两个篝火, 目标是室外旁边有棵树的篝火。", indent=1),
    html.line("推荐三周目才来这里, 主要目的是刷纽扣。", indent=1),
    html.gap(),
    html.line("赤龙古堡-残丝长巷篝火", bold=True),
    html.line("残丝长巷附近只有三个篝火, 目标是唯一在室内的篝火。", indent=1),
    html.line("推荐三周目才来这里, 主要目的是刷纽扣。", indent=1),
    html.gap(),
    html.line(
        "开启<b>自动前往目标地点</b>后, 可从大世界通过 F4 活动自动前往(目前支持残丝长巷篝火)。"
    ),
)

EN_INST = html.join(
    html.line(
        "Manually teleport to the target checkpoint. "
        f"{html.inline('Do not rotate the camera', '#FF5555', bold=True)}. "
        "Start the task immediately.",
    ),
    html.gap(),
    html.line(
        "Chocolate Volcano — Leftmost checkpoint on the bottom layer",
        bold=True,
    ),
    html.line(
        "The volcano has two layers. Choose the leftmost checkpoint on the <b>bottom layer</b>.",
        indent=1,
    ),
    html.line(
        "This checkpoint is only accessible in New Game+ (NG+). "
        "Recommended for grinding to Lv.100.",
        indent=1,
    ),
    html.line('<a href="https://b23.tv/qsEVcDO">Video Guide</a>', indent=1),
    html.gap(),
    html.line("Red Dragon Castle — Dragon Tower outdoor checkpoint", bold=True),
    html.line(
        "There are only two checkpoints in the Dragon Tower. "
        "Choose the outdoor one next to a tree.",
        indent=1,
    ),
    html.line("Recommended for NG++ (3rd playthrough), mainly for farming Buttons.", indent=1),
    html.gap(),
    html.line("Red Dragon Castle — Silken Alley checkpoint", bold=True),
    html.line(
        "There are only three checkpoints near Silken Alley. Choose the only indoor one.",
        indent=1,
    ),
    html.line("Recommended for NG++ (3rd playthrough), mainly for farming Buttons.", indent=1),
    html.gap(),
    html.line(
        "Enable <b>Auto Navigate to Target</b> to start from the overworld via F4 events "
        "(currently supported for the Silken Alley checkpoint)."
    ),
)


class DSDFarmTask(DSDUIOffsetMixin, NTEOneTimeTask, BaseCombatTask):
    CONF_LOCATION = "位置"
    CONF_AUTO_NAVIGATE = "自动前往目标地点"
    CONF_USE_ULT = "使用终结技"
    CONF_DONT_SWITCH = "战斗时不切人"
    CONF_MAX_COMBAT_TIME = "战斗时长上限"
    CONF_WAIT_FULL_DURATION = "战斗后等待至时长上限"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.group_name = "活动"
        self.group_icon = task_icon("activity")
        self.name = "九百九十九夜"
        self.icon = task_icon("999_night")
        self.description = "挂机刷经验"
        self.instructions = (INST, EN_INST)
        self.locations = [
            "巧克力火山-底层最左边的篝火",
            "赤龙古堡-龙之高塔室外篝火",
            "赤龙古堡-残丝长巷篝火",
        ]
        self.add_rounds_config()
        self.default_config.update(
            {
                self.CONF_LOCATION: self.locations[0],
                self.CONF_AUTO_NAVIGATE: False,
                self.CONF_USE_ULT: True,
                self.CONF_DONT_SWITCH: False,
                self.CONF_MAX_COMBAT_TIME: 1200,
                self.CONF_WAIT_FULL_DURATION: False,
            }
        )
        self.config_description.update(
            {
                self.CONF_AUTO_NAVIGATE: (
                    "启动时从大世界经 F4 活动自动前往目标篝火后再开始循环"
                    "(目前支持赤龙古堡-残丝长巷篝火)"
                ),
            }
        )

        self.config_type.update(
            {
                self.CONF_LOCATION: {
                    "type": "drop_down",
                    "options": self.locations,
                },
            }
        )
        self.combat_detect_policy.miss_required = 3
        self.combat_detect_policy.uncertain_seconds = 2
        self.do_teleport_on_spot = False
        self.team_dead = False

    def run(self):
        self.sleep_check_skip.all = True
        super().run()
        try:
            self.do_run()
        except TaskDisabledException:
            pass
        except Exception as e:
            self.log_error("DSDFarmTask Error", e)
        finally:
            self.sleep_check_skip.all = True

    def do_run(self):
        self.do_teleport_on_spot = False
        if self.config.get(self.CONF_AUTO_NAVIGATE, False):
            self.prepare_to_target_location()
        self.deside_map_zoom()
        self.start_rounds()
        while self.begin_round():
            self.wait_until(
                self.find_interac,
                time_out=10,
                raise_if_not_found=True,
            )
            self.wait_until(
                lambda: not self.is_in_team(),
                pre_action=lambda: self.send_interac(handle_claim=False),
                time_out=10,
                raise_if_not_found=True,
            )
            self.sleep(2)
            self.refresh_monster()
            self.ensure_main()
            if self.do_teleport_on_spot:
                self.sleep(0.5)
                self.teleport_on_spot(zoom=None)
                self.ensure_main()
            self.deside_action()
            self.next_frame()
            self.add_success()
        self.finish_rounds()

    def prepare_to_target_location(self):
        location = self.config.get(self.CONF_LOCATION, None)
        if location == self.locations[2]:
            self._navigate_to_silken_alley()
            return
        self.log_warning(f"自动前往目标地点暂不支持: {location}, 跳过前置导航")

    def _is_in_999nights_world(self) -> bool:
        exp_box = self.box_of_screen(0.33, 0.955, 0.42, 1.0, name="dsd_exp_bar")
        return bool(self.ocr(box=exp_box, match=re.compile(r"EXP", re.IGNORECASE)))

    def _navigate_to_silken_alley(self):
        if self._is_in_999nights_world():
            self.log_info("已在 999 夜世界内, 跳过 F4 活动与公寓入口")
        else:
            self._open_999nights_event_and_teleport()
            self._enter_valen_continent_from_apartment()
        need_enter_castle = self._teleport_to_red_dragon_castle_entrance()
        if need_enter_castle is False:
            self._teleport_to_silken_alley_bonfire(map_already_open=True)
            return
        self._enter_red_dragon_castle()
        self._teleport_to_silken_alley_bonfire()

    def _open_999nights_event_and_teleport(self):
        self.openF4panel()
        if not self.find_one(Labels.event_999nights):
            btn = self.wait_until(
                lambda: self.find_one(Labels.f4_permanent_events_button),
                time_out=5,
                raise_if_not_found=True,
            )
            self.operate_click(btn, after_sleep=1)
        entry = self.wait_until(
            lambda: self.find_one(Labels.event_999nights),
            time_out=5,
            raise_if_not_found=True,
        )
        self.operate_click(entry, after_sleep=1)
        matches = self.wait_ocr(
            box=self.box_of_screen(0.45, 0.60, 1.0, 1.0),
            match=re.compile(r"前往参与"),
            time_out=10,
            raise_if_not_found=True,
        )
        self.operate_click(matches[0], after_sleep=1)
        self.wait_until(
            lambda: self.find_traval_button() or self.is_in_team(),
            time_out=15,
            raise_if_not_found=False,
        )
        if self.find_traval_button():
            self.click_traval_button(raise_if_not_found=True)
        self.wait_in_team(time_out=60, settle_time=1)
        self.sleep(0.5)

    def _enter_valen_continent_from_apartment(self):
        self.middle_click(after_sleep=0.3)
        self.send_key_down("w")
        try:
            self.sleep(1.5)
        finally:
            self.send_key_up("w")
        if not self.find_interac():
            self.send_key_down("d")
            try:
                self.wait_until(
                    self.find_interac,
                    time_out=6,
                    raise_if_not_found=True,
                )
            finally:
                self.send_key_up("d")
        self.wait_until(
            lambda: not self.is_in_team(),
            pre_action=lambda: self.send_interac(handle_claim=False),
            time_out=10,
            raise_if_not_found=True,
        )
        matches = self.wait_ocr(
            box=self.box_of_screen(0.65, 0.70, 1.0, 0.95),
            match=re.compile(r"进入[沃瓦]伦大陆|[沃瓦]伦大陆"),
            time_out=15,
            raise_if_not_found=True,
        )
        self.operate_click(matches[0], after_sleep=1)
        self.wait_in_team(time_out=60, settle_time=1)
        self.sleep(0.5)

    def _teleport_to_red_dragon_castle_entrance(self) -> bool:
        self.wait_until(
            lambda: self.find_one(Labels.map_zoom_in) or self.ocr(match=re.compile(r"赤龙古堡")),
            time_out=20,
            pre_action=lambda: self.send_key("m", interval=2),
            raise_if_not_found=True,
        )
        self.sleep(1)
        title_box = self.box_of_screen(0.0, 0.0, 0.22, 0.16, name="map_title_banner")
        if self.ocr(box=title_box, match=re.compile(r"赤龙古堡")):
            self.log_info("已在赤龙古堡地图内, 跳过入口传送与进门")
            return False
        labels = self.wait_ocr(
            box=self.box_of_screen(0.18, 0.12, 1.0, 1.0),
            match=re.compile(r"赤龙古堡"),
            time_out=10,
            raise_if_not_found=True,
        )
        px, py = self._find_red_dragon_castle_portal(self.frame, labels[0])
        self.operate_click(px, py, after_sleep=0.5)
        self.click_traval_button(raise_if_not_found=True)
        self.wait_in_team(time_out=60, settle_time=1)
        self.sleep(0.5)
        return True

    @staticmethod
    def _find_red_dragon_castle_portal(frame, label_box):
        fh, fw = frame.shape[:2] if frame is not None else (0, 0)
        fallback_x = round(label_box.x + label_box.width * 0.5 - label_box.width * 0.75)
        fallback_y = round(label_box.y + label_box.height * 0.5 + label_box.height * 7.9)
        if fw > 0 and fh > 0:
            fallback_x = max(0, min(fw - 1, fallback_x))
            fallback_y = max(0, min(fh - 1, fallback_y))
            x1 = max(0, round(label_box.x - label_box.width * 1.0))
            y1 = max(0, round(label_box.y + label_box.height * 3.0))
            x2 = min(fw, round(label_box.x + label_box.width * 0.8))
            y2 = min(fh, round(label_box.y + label_box.height * 12.0))
            if x2 > x1 and y2 > y1:
                roi = frame[y1:y2, x1:x2]
                hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
                h, s, v = cv2.split(hsv)
                mask = ((h >= 5) & (h <= 18) & (s >= 140) & (v >= 110)).astype(np.uint8) * 255
                kernel_size = max(15, round(label_box.height * 0.8)) | 1
                dilated = cv2.dilate(mask, np.ones((kernel_size, kernel_size), np.uint8))
                num_labels, labels, _stats, _centroids = cv2.connectedComponentsWithStats(dilated)
                min_raw = max(15, round(40 * (fh / 1440) ** 2))
                best_id = 0
                best_count = 0
                for comp_id in range(1, num_labels):
                    count = int(np.count_nonzero((labels == comp_id) & (mask > 0)))
                    if count > best_count:
                        best_count = count
                        best_id = comp_id
                if best_id > 0 and best_count >= min_raw:
                    ys, xs = np.where((labels == best_id) & (mask > 0))
                    return x1 + round(float(xs.mean())), y1 + round(float(ys.mean()))
        return fallback_x, fallback_y

    def _enter_red_dragon_castle(self):
        self.middle_click(after_sleep=0.3)
        self.send_key_down("w")
        try:
            found = self.wait_until(
                self.find_interac,
                time_out=8,
                raise_if_not_found=False,
            )
        finally:
            self.send_key_up("w")
        if not found:
            raise CannotFindException("未找到赤龙古堡入口交互提示")
        self.wait_until(
            lambda: not self.is_in_team(),
            pre_action=lambda: self.send_interac(handle_claim=False),
            time_out=10,
            raise_if_not_found=True,
        )
        self.wait_in_team(time_out=60, settle_time=1)
        self.sleep(0.5)

    def _teleport_to_silken_alley_bonfire(self, map_already_open=False):
        if not map_already_open:
            self.open_map(zoom=None)
        pattern = re.compile(r"残丝长巷")
        labels = self.ocr(match=pattern)
        for _ in range(2):
            if labels:
                break
            self.operate_click(0.050, 0.680, after_sleep=0.8)
            labels = self.ocr(match=pattern)
        if not labels:
            self.swipe_relative(0.35, 0.35, 0.70, 0.70, duration=0.5, after_sleep=0.8)
            labels = self.wait_ocr(match=pattern, time_out=5, raise_if_not_found=False)

        target = None
        if labels:
            label = labels[0]
            if self._is_player_at_silken_alley_bonfire(self.frame, label):
                self.log_info("已在赤龙古堡-残丝长巷室内篝火旁, 直接关闭地图开始循环")
                self.wait_until(
                    self.is_in_team,
                    pre_action=lambda: self.send_key("esc", interval=1.5),
                    time_out=15,
                    raise_if_not_found=True,
                )
                self.sleep(0.5)
                return
            fh, fw = self.frame.shape[:2]
            x1 = max(0, round(label.x - label.width * 2.0))
            y1 = max(0, round(label.y - label.height * 6.0))
            x2 = min(fw, round(label.x + label.width * 0.5))
            y2 = min(fh, round(label.y))
            if x2 > x1 and y2 > y1:
                search_box = Box(x=x1, y=y1, to_x=x2, to_y=y2, name="silken_alley_bonfires")
                bonfires = self.find_feature(
                    Labels.bonfire_teleport,
                    box=search_box,
                    threshold=0.7,
                )
                target = self._select_silken_alley_bonfire(self.frame, bonfires, label)
        else:
            fallback_box = self.box_of_screen(0.05, 0.05, 0.60, 0.60)
            bonfires = self.find_feature(
                Labels.bonfire_teleport,
                box=fallback_box,
                threshold=0.7,
            )
            lit = [tp for tp in bonfires if self._is_lit_bonfire(self.frame, tp)]
            if lit:
                target = min(lit, key=lambda tp: tp.y)

        if target is None:
            raise CannotFindException("未找到赤龙古堡-残丝长巷篝火传送点")

        self.operate_click(target, after_sleep=0.5)
        self.click_traval_button(raise_if_not_found=True)
        self.wait_in_team(time_out=60, settle_time=1)
        self.sleep(0.5)

    @staticmethod
    def _silken_alley_indoor_roi(frame, label_box) -> tuple[int, int, int, int] | None:
        if frame is None:
            return None
        fh, fw = frame.shape[:2]
        if fw <= 0 or fh <= 0:
            return None
        x1 = max(0, round(label_box.x - label_box.width * 1.6))
        y1 = max(0, round(label_box.y - label_box.height * 5.0))
        x2 = min(fw, round(label_box.x - label_box.width * 0.2))
        y2 = min(fh, round(label_box.y - label_box.height * 1.2))
        if x2 <= x1 or y2 <= y1:
            return None
        return (x1, y1, x2, y2)

    @classmethod
    def _is_player_at_silken_alley_bonfire(cls, frame, label_box) -> bool:
        bounds = cls._silken_alley_indoor_roi(frame, label_box)
        if bounds is None:
            return False
        x1, y1, x2, y2 = bounds
        roi = frame[y1:y2, x1:x2]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        yellow_px = int(np.count_nonzero((h >= 15) & (h <= 40) & (s >= 90) & (v >= 170)))
        min_yellow = max(30, round(60 * (label_box.height / 37.0) ** 2))
        return yellow_px >= min_yellow

    @staticmethod
    def _is_lit_bonfire(frame, box) -> bool:
        if frame is None:
            return False
        crop = box.crop_frame(frame)
        if crop is None or crop.size == 0:
            return False
        _b, g, r = cv2.split(crop)
        pink_px = int(np.count_nonzero((r > 170) & ((r.astype(np.int16) - g.astype(np.int16)) > 25)))
        return (pink_px / (crop.shape[0] * crop.shape[1])) >= 0.05

    @classmethod
    def _select_silken_alley_bonfire(cls, frame, bonfires, label_box):
        min_x = label_box.x - label_box.width * 2.0
        max_x = label_box.x + label_box.width * 0.5
        candidates = [
            tp
            for tp in bonfires
            if cls._is_lit_bonfire(frame, tp)
            and tp.center()[1] < label_box.y
            and min_x <= tp.center()[0] <= max_x
        ]
        if not candidates:
            return None
        target_x = label_box.x - label_box.width * 0.91
        target_y = label_box.y - label_box.height * 3.13
        return min(
            candidates,
            key=lambda tp: (tp.center()[0] - target_x) ** 2 + (tp.center()[1] - target_y) ** 2,
        )

    def sleep_check(self):
        super().sleep_check()
        if self.check_monthly_card():
            self.handle_monthly_card()

    def refresh_monster(self):
        box = self.box_of_screen(0.470, 0.869, 0.534, 0.928)
        if not self.run_and_check_changed(
            lambda: self.operate_click(0.057, 0.218),
            snap_box=box,
            check_box=box.scale(1.1, 1.1),
            after_sleep=0.5,
        ):
            return

        def click_no_remind():
            box = self.wait_until(
                lambda: self.find_one(Labels.no_remind_today, horizontal_variance=0.1), time_out=3
            )
            self.operate_click(box, after_sleep=0.5)

        self.wait_click_confirm(
            range=(0.650, 0.611, 0.707, 0.708),
            on_found=click_no_remind,
            time_out=3,
        )

    def deside_map_zoom(self):
        location = self.config.get(self.CONF_LOCATION, None)
        if location == self.locations[0]:
            self.map_zoom(zoom="max")
        elif location == self.locations[1]:
            self.map_zoom(zoom="mid")
        elif location == self.locations[2]:
            self.map_zoom(zoom="mid")

    def deside_action(self):
        self.do_teleport_on_spot = False
        location = self.config.get(self.CONF_LOCATION, None)

        if location == self.locations[0]:
            self.location_0()
        elif location == self.locations[1]:
            self.location_1()
        elif location == self.locations[2]:
            self.location_2()

    def location_0(self):
        if self.walk_until_combat(run=True, delay=1):
            self.deside_combat_action()
        self.sleep(0.5)
        self.ensure_teleport(lambda: self.teleport_to_nearest_bonfire())

    def location_1(self):
        self.send_key_down("w")
        self.sleep(0.37)
        self.send_key_down("lshift")
        self.sleep(0.12)
        self.send_key_up("lshift")
        self.sleep(4.11)
        self.send_key_up("w")
        self.sleep(0.51)
        self.send_key_down("s")
        self.sleep(0.40)
        self.send_key_up("s")
        self.sleep(0.18)
        self.send_key_down("d")
        self.sleep(0.36)
        self.send_key_down("w")
        self.sleep(0.5)
        for _ in range(5):
            self.send_key_down("d")
            self.sleep(0.5)
            self.send_key_up("d")
            self.sleep(0.8)
        self.sleep(2)
        self.send_key_up("w")
        if self.wait_until(self.in_combat, time_out=10):
            self.deside_combat_action()
        self.sleep(0.5)
        box = self.box_of_screen(0.498, 0.102, 0.931, 0.827)
        self.ensure_teleport(lambda: self.teleport_to_top_bonfire(box))

    def location_2(self):
        self.send_key_down("w")
        self.sleep(0.20)
        self.send_key("lshift")
        self.sleep(2.80)
        self.send_key_down("a")
        self.sleep(0.10)
        self.send_key_up("w")
        self.sleep(2.10)
        self.send_key_up("a")
        if self.wait_until(self.in_combat, time_out=10):
            self.deside_combat_action()
        self.sleep(0.5)
        box = self.box_of_screen(0.410, 0.234, 0.560, 0.556)
        self.do_teleport_on_spot = True
        self.ensure_teleport(lambda: self.teleport_to_top_bonfire(box))

    def ensure_teleport(self, fun):
        origin_fun = None
        if self.team_dead:
            origin_fun = fun

            def teleport_on_spot_without_zoom():
                return self.teleport_on_spot(zoom=None)

            fun = teleport_on_spot_without_zoom
        switch = False
        while True:
            if fun():
                return True
            self.ensure_main()
            self.sleep(0.5)
            key = "w" if switch else "s"
            self.send_key(key, down_time=3)
            switch = not switch
            if origin_fun:
                fun = origin_fun

    def deside_combat_action(self):
        max_combat_time = self.config.get(self.CONF_MAX_COMBAT_TIME, 1200)

        session = self.combat_session
        session.switch_enabled = not self.config.get(self.CONF_DONT_SWITCH, False)
        session.use_ultimate = self.config.get(self.CONF_USE_ULT, True)
        start_combat = self.clock.now()
        self.combat_once(max_combat_time=max_combat_time)
        self.team_dead = False
        while not self.is_in_team():
            self.team_dead = True
            self.operate_click(0.501, 0.777, after_sleep=0.5)
            self.send_key("esc", after_sleep=2)
            self.next_frame()
        if self.team_dead:
            return
        if self.config.get(self.CONF_WAIT_FULL_DURATION):
            remaining_time = max_combat_time - (self.clock.now() - start_combat)
            if remaining_time > 0:
                self.log_info(f"战斗提前结束, 原地等待 {remaining_time:.1f} 秒以补齐时长上限。")
                self.sleep(remaining_time)

    def map_zoom(self, zoom="max"):
        self.ensure_main()
        self.open_map(zoom=None)
        if zoom == "max":
            self.operate_click(0.050, 0.378)
        elif zoom == "mid":
            self.operate_click(0.050, 0.527)
        self.sleep(1)
        self.ensure_main()

    def teleport_to_nearest_bonfire(self, threshold=0.7, time_out=10):
        self.ensure_main()
        self.open_map(zoom=None)
        to_find = [Labels.bonfire_teleport]
        template_boxes = [self.get_box_by_name(label) for label in to_find]
        max_template_size = max(
            max(template_box.width, template_box.height) for template_box in template_boxes
        )
        step = max(max_template_size, self.width_of_screen(0.02), 1)
        center_x = self.width_of_screen(0.5)
        center_y = self.height_of_screen(0.5)
        max_radius = max(self.width, self.height)

        def find_teleport():
            radius = step
            while radius <= max_radius:
                x = max(0, center_x - radius)
                y = max(0, center_y - radius)
                to_x = min(self.width, center_x + radius)
                to_y = min(self.height, center_y + radius)
                box = Box(x=x, y=y, to_x=to_x, to_y=to_y, name="nearest_map_teleport")
                teleport = self.find_best_match_in_box(box, to_find, threshold=threshold)
                if teleport:
                    return teleport
                radius += step

        teleport = self.wait_until(find_teleport, time_out=time_out, raise_if_not_found=True)
        self.log_info(f"found nearest map teleport {teleport}")
        self.operate_click(teleport, action_name="click_nearest_map_teleport")
        self.sleep(0.5)
        return self.click_traval_button(raise_if_not_found=False)

    def teleport_to_bonfire(self, box: Box = None, threshold=0.7, order=1):
        self.ensure_main()
        self.open_map(zoom=None)
        if not box:
            box = self.pos.screen.main_viewport.to_box()

        teleports = self.find_feature(Labels.bonfire_teleport, box=box, threshold=threshold)
        if not teleports:
            return False

        self.log_info(f"found map teleports {teleports}")

        center_box = self.pos.screen.center.to_box()
        teleports.sort(key=lambda tp: tp.center_distance(center_box))

        if len(teleports) >= order:
            teleport = teleports[order - 1]
        else:
            teleport = teleports[-1]

        self.operate_click(teleport, action_name="click_map_teleport")
        self.sleep(0.5)
        return self.click_traval_button(raise_if_not_found=False)

    def teleport_to_top_bonfire(self, box: Box, threshold=0.7):
        self.ensure_main()
        self.open_map(zoom=None)

        teleports = self.find_feature(Labels.bonfire_teleport, box=box, threshold=threshold)
        if not teleports:
            return False

        self.log_info(f"found map teleports {teleports}")

        teleport = min(teleports, key=lambda teleport: teleport.y)
        self.operate_click(teleport, action_name="click_map_teleport")
        self.sleep(0.5)
        return self.click_traval_button(raise_if_not_found=False)
