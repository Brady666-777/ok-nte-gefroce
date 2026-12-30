"""Browser capture settings for cloud platforms in ok-nte."""

from ok import og

PLATFORM_PW = "Perfect World Cloud"
PLATFORM_GFN = "GeForce NOW"
PLATFORMS = {
    PLATFORM_PW: {
        "url": "https://yh.wanmei.com/cloud/",
        "nick": "云游戏(未经充分测试, 需要Win11并安装Chrome或Edge)",
    },
    PLATFORM_GFN: {
        "url": "https://play.geforcenow.com/",
        "nick": "GeForce NOW (需要Win11并安装Chrome或Edge)",
    },
}
RESOLUTIONS = {
    "3840x2160": (3840, 2160),
    "2560x1440": (2560, 1440),
    "1920x1080": (1920, 1080),
}
GAME_LANGUAGES = {
    "Simplified Chinese": "zh_CN",
    "Traditional Chinese": "zh_TW",
    "English": "en_US",
}


def _settings():
    if og.global_config is None:
        return {}
    settings = og.global_config.get_config("Cloud Game")
    return settings if isinstance(settings, dict) else {}


def cloud_platform(settings=None) -> str:
    data = settings if settings is not None else _settings()
    platform = data.get("Cloud Platform")
    return platform if platform in PLATFORMS else PLATFORM_PW


def is_geforce_now(settings=None) -> bool:
    return cloud_platform(settings) == PLATFORM_GFN


def cloud_game_lang(settings=None) -> str:
    data = settings if settings is not None else _settings()
    return GAME_LANGUAGES.get(data.get("Cloud Game Language"), "zh_CN")


def _apply_platform_settings(browser, settings):
    if is_geforce_now(settings):
        # Match ok-wuthering-waves: read decoded WebRTC frames directly so resize/fullscreen
        # and browser chrome do not drop WGC frames. Keep native Pointer Lock on GFN.
        browser["capture"] = "webrtc"
        browser["pointer_lock_mode"] = "real"
        browser["fake_pointer_lock"] = False
    else:
        browser.pop("capture", None)
        browser.pop("pointer_lock_mode", None)
        browser.pop("fake_pointer_lock", None)


def apply_browser_settings(browser):
    settings = _settings()
    if settings.get("Enable Cloud Game") is False:
        browser.clear()
        return
    if "Cloud Platform" in settings:
        platform_cfg = PLATFORMS[cloud_platform(settings)]
        browser["url"] = platform_cfg["url"]
        browser["nick"] = platform_cfg["nick"]
    resolution = RESOLUTIONS.get(settings.get("Screen Resolution"))
    if resolution:
        browser["resolution"] = resolution
    _apply_platform_settings(browser, settings)


def sync_browser_platform(browser=None, device_manager=None) -> bool:
    """Keep browser URL/nick, capture mode, and pointer lock in sync when platform changes."""
    settings = _settings()
    if browser is None:
        app_config = getattr(og, "config", None)
        browser = app_config.get("browser") if isinstance(app_config, dict) else None
    if not isinstance(browser, dict) or not browser or "Cloud Platform" not in settings:
        return False
    platform_cfg = PLATFORMS[cloud_platform(settings)]
    want_gfn = is_geforce_now(settings)
    mode_matches = (
        browser.get("capture") == "webrtc"
        and browser.get("pointer_lock_mode") == "real"
        and browser.get("fake_pointer_lock") is False
        if want_gfn
        else (
            "capture" not in browser
            and "pointer_lock_mode" not in browser
            and "fake_pointer_lock" not in browser
        )
    )
    if (
        browser.get("url") == platform_cfg["url"]
        and browser.get("nick") == platform_cfg["nick"]
        and mode_matches
    ):
        return False
    browser["url"] = platform_cfg["url"]
    browser["nick"] = platform_cfg["nick"]
    _apply_platform_settings(browser, settings)
    manager = (
        device_manager
        if device_manager is not None
        else getattr(og, "device_manager", None)
    )
    if manager is not None and hasattr(manager, "update_browser_device"):
        manager.update_browser_device()
        try:
            from ok.core.events import communicate

            communicate.adb_devices.emit(True)
        except Exception:
            pass
    return True
