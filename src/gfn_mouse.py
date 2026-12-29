"""Foreground Windows mouse input adapted from ok-script-gforce and ok-nte GFN.
Copyright (c) 2026 ok-oldking and contributors. See LICENSE.txt.
"""
import ctypes
from contextlib import contextmanager
from ctypes import wintypes

import win32gui


class CloudInputError(RuntimeError):
    """Input refused; restore the page and explicitly resume the task."""


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _InputUnion(ctypes.Union):
    _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]


class INPUT(ctypes.Structure):
    _anonymous_ = ("data",)
    _fields_ = [("type", wintypes.DWORD), ("data", _InputUnion)]


MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_WHEEL = 0x0800
BUTTONS = {
    "left": (2, 4, 0),
    "right": (8, 16, 0),
    "middle": (32, 64, 0),
    "mouse4": (128, 256, 1),
    "mouse5": (128, 256, 2),
}


class WindowsCloudInput:
    """Documented user32 input, with checked return counts and pointer-sized ABI."""

    def __init__(self):
        self.user32 = ctypes.WinDLL("user32", use_last_error=True)
        self.user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int]
        self.user32.SendInput.restype = wintypes.UINT
        self.user32.SetThreadDpiAwarenessContext.argtypes = [ctypes.c_void_p]
        self.user32.SetThreadDpiAwarenessContext.restype = ctypes.c_void_p

    @contextmanager
    def physical_pixels(self):
        previous = self.user32.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))
        if not previous:
            raise CloudInputError("Cannot establish per-monitor DPI coordinates")
        try:
            yield
        finally:
            self.user32.SetThreadDpiAwarenessContext(previous)

    def foreground(self, hwnd):
        return bool(
            hwnd
            and win32gui.IsWindow(hwnd)
            and not win32gui.IsIconic(hwnd)
            and win32gui.GetForegroundWindow() == hwnd
        )

    def send(self, event):
        ctypes.set_last_error(0)
        if self.user32.SendInput(1, ctypes.byref(event), ctypes.sizeof(INPUT)) != 1:
            raise CloudInputError(
                f"SendInput failed (error {ctypes.get_last_error()}); "
                "check desktop and integrity level; no automatic elevation"
            )

    def mouse(self, flags, dx=0, dy=0, data=0):
        self.send(INPUT(type=0, mi=MOUSEINPUT(dx, dy, data & 0xFFFFFFFF, flags, 0, 0)))

    def move_relative(self, dx, dy):
        self.mouse(MOUSEEVENTF_MOVE, int(dx), int(dy))

    def wheel(self, delta):
        self.mouse(MOUSEEVENTF_WHEEL, 0, 0, int(delta))

    def position(self):
        with self.physical_pixels():
            return win32gui.GetCursorPos()

    def move_to(self, x, y):
        with self.physical_pixels():
            left, top, width, height = [
                self.user32.GetSystemMetrics(i) for i in (76, 77, 78, 79)
            ]
            if not (
                width > 1
                and height > 1
                and left <= x < left + width
                and top <= y < top + height
            ):
                raise CloudInputError("Point is outside the virtual desktop")
            self.mouse(
                0x8000 | 0x4000 | 1,
                int((x - left + 0.5) * 65536 / width),
                int((y - top + 0.5) * 65536 / height),
            )


def _viewport_rect(capture):
    getter = getattr(capture, "get_viewport_rect", None)
    if callable(getter):
        return getter()
    rects = []

    def collect(child_hwnd, _):
        if (
            win32gui.IsWindowVisible(child_hwnd)
            and win32gui.GetClassName(child_hwnd) == "Chrome_RenderWidgetHostHWND"
        ):
            left, top, right, bottom = win32gui.GetClientRect(child_hwnd)
            if right > left and bottom > top:
                x, y = win32gui.ClientToScreen(child_hwnd, (left, top))
                rects.append((x, y, x + right - left, y + bottom - top))
        return True

    win32gui.EnumChildWindows(capture.hwnd, collect, None)
    return max(rects, key=lambda r: (r[2] - r[0]) * (r[3] - r[1]), default=None)


def screen_point(capture, size, target):
    hwnd = capture.hwnd
    if not driver.foreground(hwnd):
        raise CloudInputError("GFN browser is not foreground")
    with driver.physical_pixels():
        rect = _viewport_rect(capture)
        if not rect:
            raise CloudInputError("No browser renderer")
        left, top, right, bottom = rect
        w, h = size
        if (
            min(w, h, right - left, bottom - top) <= 0
            or abs((right - left) / w - (bottom - top) / h) > 0.01
        ):
            raise CloudInputError("GFN renderer and viewport do not match")
        x, y = target
        point = (
            left + int((x + 0.5) * (right - left) / w),
            top + int((y + 0.5) * (bottom - top) / h),
        )
        hit = win32gui.WindowFromPoint(point)
        if hit != hwnd and (
            not hit
            or not win32gui.IsChild(hwnd, hit)
            or win32gui.GetClassName(hit) != "Chrome_RenderWidgetHostHWND"
        ):
            raise CloudInputError("GFN target is covered")
        return point


driver = WindowsCloudInput()
