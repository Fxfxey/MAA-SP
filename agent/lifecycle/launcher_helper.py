"""Official Qt6 launcher window detection, GDI screen capture, and PP-OCR auto-start."""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import re
import sys
import time
from collections.abc import Callable, Sequence
from functools import cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from agent.core.logging_utils import create_logger
from agent.lifecycle.window_filter import EXCLUDED_WINDOW_CLASSES, WindowCandidate

PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
SRCCOPY = 0x00CC0020
DIB_RGB_COLORS = 0
BI_RGB = 0
WM_LBUTTONDOWN = 0x0201
WM_LBUTTONUP = 0x0202
MK_LBUTTON = 0x0001

_BLOCKED = re.compile(
    r"游戏中|正在运行|运行中|更新中|下载中|校验中|正在更新|继续下载|正在下载|正在校验|"
    r"无法|请勿|失败|错误|确认|取消|重试|维护中|"
    r"\b(?:running|updating|downloading|verifying|confirm|cancel|error|retry|failed)\b",
    re.IGNORECASE,
)
_START_CN_KEYWORDS: tuple[str, ...] = ("开始游戏", "启动游戏", "进入游戏")
_START_EN_RE = re.compile(r"(?i)^\s*(START|PLAY)(?:\s+GAME)?\s*$")
_UPDATE_KEYWORDS = {"更新", "立即更新", "检查更新", "下载", "update", "download"}
_OCR_REQUIRED: tuple[str, ...] = ("det.onnx", "rec.onnx", "keys.txt")
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent

OcrBoxItem = tuple[str, tuple[int, int, int, int]]


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wt.DWORD),
        ("biWidth", wt.LONG),
        ("biHeight", wt.LONG),
        ("biPlanes", wt.WORD),
        ("biBitCount", wt.WORD),
        ("biCompression", wt.DWORD),
        ("biSizeImage", wt.DWORD),
        ("biXPelsPerMeter", wt.LONG),
        ("biYPelsPerMeter", wt.LONG),
        ("biClrUsed", wt.DWORD),
        ("biClrImportant", wt.DWORD),
    ]


class _BITMAPINFO(ctypes.Structure):
    _fields_ = [("bmiHeader", _BITMAPINFOHEADER), ("bmiColors", wt.DWORD * 3)]


@cache
def _load_win32_apis() -> tuple[ctypes.WinDLL, ctypes.WinDLL, ctypes.WinDLL]:
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    user32.EnumWindows.argtypes = [ctypes.c_void_p, wt.LPARAM]
    user32.EnumWindows.restype = wt.BOOL
    user32.IsWindowVisible.argtypes = [wt.HWND]
    user32.IsWindowVisible.restype = wt.BOOL
    user32.IsIconic.argtypes = [wt.HWND]
    user32.IsIconic.restype = wt.BOOL
    user32.GetWindowTextLengthW.argtypes = [wt.HWND]
    user32.GetWindowTextLengthW.restype = ctypes.c_int
    user32.GetWindowTextW.argtypes = [wt.HWND, wt.LPWSTR, ctypes.c_int]
    user32.GetWindowTextW.restype = ctypes.c_int
    user32.GetClassNameW.argtypes = [wt.HWND, wt.LPWSTR, ctypes.c_int]
    user32.GetClassNameW.restype = ctypes.c_int
    user32.GetClientRect.argtypes = [wt.HWND, ctypes.POINTER(wt.RECT)]
    user32.GetClientRect.restype = wt.BOOL
    user32.GetWindowThreadProcessId.argtypes = [wt.HWND, ctypes.POINTER(wt.DWORD)]
    user32.GetWindowThreadProcessId.restype = wt.DWORD
    user32.GetForegroundWindow.argtypes = []
    user32.GetForegroundWindow.restype = wt.HWND
    user32.WindowFromPoint.argtypes = [wt.POINT]
    user32.WindowFromPoint.restype = wt.HWND
    user32.ClientToScreen.argtypes = [wt.HWND, ctypes.POINTER(wt.POINT)]
    user32.ClientToScreen.restype = wt.BOOL
    user32.GetDC.argtypes = [wt.HWND]
    user32.GetDC.restype = wt.HDC
    user32.ReleaseDC.argtypes = [wt.HWND, wt.HDC]
    user32.ReleaseDC.restype = ctypes.c_int
    user32.PostMessageW.argtypes = [wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM]
    user32.PostMessageW.restype = wt.BOOL

    gdi32.CreateCompatibleDC.argtypes = [wt.HDC]
    gdi32.CreateCompatibleDC.restype = wt.HDC
    gdi32.CreateCompatibleBitmap.argtypes = [wt.HDC, ctypes.c_int, ctypes.c_int]
    gdi32.CreateCompatibleBitmap.restype = wt.HBITMAP
    gdi32.SelectObject.argtypes = [wt.HDC, wt.HGDIOBJ]
    gdi32.SelectObject.restype = wt.HGDIOBJ
    gdi32.BitBlt.argtypes = [
        wt.HDC,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        wt.HDC,
        ctypes.c_int,
        ctypes.c_int,
        wt.DWORD,
    ]
    gdi32.BitBlt.restype = wt.BOOL
    gdi32.GetDIBits.argtypes = [
        wt.HDC,
        wt.HBITMAP,
        wt.UINT,
        wt.UINT,
        ctypes.c_void_p,
        ctypes.c_void_p,
        wt.UINT,
    ]
    gdi32.GetDIBits.restype = ctypes.c_int
    gdi32.DeleteObject.argtypes = [wt.HGDIOBJ]
    gdi32.DeleteObject.restype = wt.BOOL
    gdi32.DeleteDC.argtypes = [wt.HDC]
    gdi32.DeleteDC.restype = wt.BOOL

    kernel32.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
    kernel32.OpenProcess.restype = wt.HANDLE
    kernel32.QueryFullProcessImageNameW.argtypes = [
        wt.HANDLE,
        wt.DWORD,
        wt.LPWSTR,
        ctypes.POINTER(wt.DWORD),
    ]
    kernel32.QueryFullProcessImageNameW.restype = wt.BOOL
    kernel32.CloseHandle.argtypes = [wt.HANDLE]
    kernel32.CloseHandle.restype = wt.BOOL
    return user32, gdi32, kernel32


def window_executable(hwnd: int) -> Path | None:
    """Read the owning process image without logging any local path."""
    user32, _gdi32, kernel32 = _load_win32_apis()
    pid = wt.DWORD(0)
    if not user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid)) or not pid.value:
        return None
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
    if not handle:
        return None
    try:
        size = wt.DWORD(1024)
        buf = ctypes.create_unicode_buffer(1024)
        if not kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
            return None
        return Path(buf.value)
    finally:
        kernel32.CloseHandle(handle)


def matches_launcher(image: Path | None, name: str, install_root: Path) -> bool:
    """Require both the regional process name and the selected installation."""
    return (
        image is not None
        and image.name.casefold() == name.casefold()
        and image.resolve().is_relative_to(install_root)
    )


def find_launcher_window(
    process_names: Sequence[str], *, install_root: Path
) -> WindowCandidate | None:
    """Find one unambiguous launcher window in the selected installation."""
    if sys.platform != "win32":
        return None
    if len(process_names) != 1:
        return None

    user32, _gdi32, _kernel32 = _load_win32_apis()
    matches: list[WindowCandidate] = []

    @ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
    def callback(hwnd: int, _lparam: int) -> bool:
        if not user32.IsWindowVisible(hwnd):
            return True
        cls_buf = ctypes.create_unicode_buffer(128)
        user32.GetClassNameW(hwnd, cls_buf, 128)
        if cls_buf.value in EXCLUDED_WINDOW_CLASSES or cls_buf.value == "UnrealWindow":
            return True
        minimized = bool(user32.IsIconic(hwnd))
        rect = wt.RECT()
        user32.GetClientRect(hwnd, ctypes.byref(rect))
        width, height = int(rect.right - rect.left), int(rect.bottom - rect.top)
        if not minimized and (width < 400 or height < 300):
            return True
        try:
            if not matches_launcher(window_executable(hwnd), process_names[0], install_root):
                return True
        except (OSError, RuntimeError):
            create_logger("maa_sp.launcher").warning("读取窗口进程路径失败，取消本次识别。")
            matches.clear()
            return False
        tlen = user32.GetWindowTextLengthW(hwnd)
        title_buf = ctypes.create_unicode_buffer(max(1, tlen + 1))
        if tlen > 0:
            user32.GetWindowTextW(hwnd, title_buf, tlen + 1)
        matches.append(
            WindowCandidate(
                hwnd=int(hwnd),
                title=title_buf.value,
                class_name=cls_buf.value,
                visible=True,
                minimized=minimized,
                client_width=width,
                client_height=height,
            )
        )
        return True

    user32.EnumWindows(callback, 0)
    return matches[0] if len(matches) == 1 else None


def capture_window_screen_bgr(hwnd: int) -> np.ndarray | None:
    """Capture only the foreground launcher's client area without stealing focus."""
    if sys.platform != "win32":
        return None
    user32, gdi32, _kernel32 = _load_win32_apis()
    if user32.IsIconic(hwnd) or user32.GetForegroundWindow() != hwnd:
        return None

    rect = wt.RECT()
    if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
        return None
    width, height = int(rect.right - rect.left), int(rect.bottom - rect.top)
    if width < 200 or height < 150:
        return None
    screen_dc = user32.GetDC(hwnd)
    if not screen_dc:
        return None
    mem_dc: Any = None
    hbmp: Any = None
    old_obj: Any = None
    try:
        mem_dc = gdi32.CreateCompatibleDC(screen_dc)
        hbmp = gdi32.CreateCompatibleBitmap(screen_dc, width, height)
        if not mem_dc or not hbmp:
            return None
        old_obj = gdi32.SelectObject(mem_dc, hbmp)
        if not old_obj or not gdi32.BitBlt(mem_dc, 0, 0, width, height, screen_dc, 0, 0, SRCCOPY):
            return None
        gdi32.SelectObject(mem_dc, old_obj)
        old_obj = None
        bmi = _BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth = width
        bmi.bmiHeader.biHeight = -height
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32
        bmi.bmiHeader.biCompression = BI_RGB
        buf = (ctypes.c_ubyte * (width * height * 4))()
        rows = gdi32.GetDIBits(mem_dc, hbmp, 0, height, buf, ctypes.byref(bmi), DIB_RGB_COLORS)
        if rows != height or user32.GetForegroundWindow() != hwnd:
            return None
        bgra = np.frombuffer(buf, dtype=np.uint8).reshape((height, width, 4))
        return bgra[:, :, :3].copy()
    finally:
        if old_obj and mem_dc:
            gdi32.SelectObject(mem_dc, old_obj)
        if hbmp:
            gdi32.DeleteObject(hbmp)
        if mem_dc:
            gdi32.DeleteDC(mem_dc)
        user32.ReleaseDC(hwnd, screen_dc)


def click_launcher(hwnd: int, x: int, y: int) -> bool:
    """Send input only to the verified window, never to the global mouse cursor."""
    user32, _gdi32, _kernel32 = _load_win32_apis()
    point = wt.POINT(x, y)
    if (
        not (0 <= x <= 0x7FFF and 0 <= y <= 0x7FFF)
        or not user32.ClientToScreen(hwnd, ctypes.byref(point))
        or user32.WindowFromPoint(point) != hwnd
        or user32.GetForegroundWindow() != hwnd
    ):
        return False
    pos = (y << 16) | x
    if not user32.PostMessageW(hwnd, WM_LBUTTONDOWN, MK_LBUTTON, pos):
        raise OSError("启动器按下消息发送失败")
    if not user32.PostMessageW(hwnd, WM_LBUTTONUP, 0, pos):
        raise OSError("启动器释放消息发送失败")
    return True


def _find_ocr_model_dir() -> Path | None:
    candidates = (
        Path("./resource/model/ocr"),
        _REPO_ROOT / "assets" / "resource" / "model" / "ocr",
        _REPO_ROOT / "install" / "resource" / "model" / "ocr",
        _REPO_ROOT / "MaaEnd" / "resource" / "model" / "ocr",
    )
    for directory in candidates:
        if directory.is_dir() and all((directory / f).is_file() for f in _OCR_REQUIRED):
            return directory
    return None


def _launcher_control(items: Sequence[OcrBoxItem]) -> OcrBoxItem | None:
    """Keep the exact status so a waiting indicator can never become a click target."""
    labels = [(text.strip(), box) for text, box in items]
    if any(_BLOCKED.search(t) or t.casefold() in _UPDATE_KEYWORDS for t, _ in labels):
        return None
    buttons = [
        (t, box)
        for t, box in labels
        if t == "等待中" or t in _START_CN_KEYWORDS or _START_EN_RE.fullmatch(t)
    ]
    return buttons[0] if len(buttons) == 1 else None


class LauncherAutoStarter:
    """Detects the official launcher window and clicks its Start button via MaaFramework PP-OCR."""

    def __init__(
        self,
        process_names: Sequence[str],
        *,
        find_window_fn: Callable[[Sequence[str]], WindowCandidate | None],
        capture_fn: Callable[[int], np.ndarray | None] = capture_window_screen_bgr,
        click_fn: Callable[[int, int, int], bool] = click_launcher,
        ocr_fn: Callable[[np.ndarray], list[OcrBoxItem]] | None = None,
    ) -> None:
        self._process_names = tuple(process_names)
        self._find_window = find_window_fn
        self._capture = capture_fn
        self._click = click_fn
        self._ocr_fn = ocr_fn
        self._stopped = False
        self._logger = create_logger("maa_sp.launcher")

    def _build_maa_ocr_runner(self) -> Callable[[np.ndarray], list[OcrBoxItem]] | None:
        ocr_dir = _find_ocr_model_dir()
        if ocr_dir is None:
            self._logger.warning("未找到本地 PP-OCR 模型目录，跳过启动器按钮自动识别。")
            return None

        from maa.controller import CustomController
        from maa.custom_action import CustomAction
        from maa.pipeline import JOCR, JRecognitionType
        from maa.resource import Resource
        from maa.tasker import Tasker

        class _NullCtrl(CustomController):
            def __init__(self) -> None:
                super().__init__()
                self._f = np.zeros((720, 1280, 3), dtype=np.uint8)

            def _ok(self, *_args: object) -> bool:
                return True

            def request_uuid(self) -> str:
                return "maa-sp-launcher-ocr"

            def screencap(self) -> np.ndarray:
                return self._f

            connect = start_app = stop_app = click = swipe = _ok
            touch_down = touch_move = touch_up = _ok
            click_key = input_text = key_down = key_up = _ok

        class _Probe(CustomAction):
            def __init__(self) -> None:
                super().__init__()
                self.img: np.ndarray | None = None
                self.items: list[OcrBoxItem] = []

            def run(self, context: Any, argv: Any) -> CustomAction.RunResult:
                self.items = []
                if self.img is None:
                    return CustomAction.RunResult(success=False)
                h, w = int(self.img.shape[0]), int(self.img.shape[1])
                detail = context.run_recognition_direct(
                    JRecognitionType.OCR, JOCR(roi=(0, 0, w, h)), self.img
                )
                if detail is not None:
                    for item in detail.all_results:
                        b = list(getattr(item, "box", [0, 0, 0, 0]))
                        if len(b) == 4:
                            self.items.append(
                                (str(getattr(item, "text", "")), (b[0], b[1], b[2], b[3]))
                            )
                return CustomAction.RunResult(success=True)

        res = Resource()
        res.use_cpu()
        if not res.post_ocr_model(ocr_dir).wait().succeeded:
            self._logger.warning("加载启动器 PP-OCR 模型失败。")
            return None
        probe = _Probe()
        ctrl = _NullCtrl()
        tasker = Tasker()
        if (
            not res.register_custom_action("__LauncherOcr", probe)
            or not ctrl.post_connection().wait().succeeded
            or not tasker.bind(res, ctrl)
        ):
            self._logger.warning("初始化启动器 OCR Tasker 失败。")
            return None
        override = {
            "__E": {
                "recognition": {"type": "DirectHit"},
                "action": {"type": "Custom", "param": {"custom_action": "__LauncherOcr"}},
            }
        }

        def _run_ocr(img: np.ndarray) -> list[OcrBoxItem]:
            probe.items = []
            probe.img = img
            if not tasker.post_task("__E", override).wait().succeeded:
                raise RuntimeError("启动器 OCR 任务失败")
            return list(probe.items)

        return _run_ocr

    def tick(self) -> bool:
        """Inspect launcher window once and click Start if ready. Returns True when clicked."""
        if self._stopped:
            return False
        win = self._find_window(self._process_names)
        if win is None or win.minimized:
            return False
        bgr = self._capture(win.hwnd)
        if bgr is None:
            return False
        orig_h, orig_w = bgr.shape[:2]

        if self._ocr_fn is None:
            self._ocr_fn = self._build_maa_ocr_runner()
            if self._ocr_fn is None:
                self._stopped = True
                return False

        ocr_h = min(orig_h, 720)
        ocr_w = max(1, round(orig_w * ocr_h / orig_h))
        ocr_img = cv2.resize(bgr, (ocr_w, ocr_h), interpolation=cv2.INTER_AREA)
        control = _launcher_control(self._ocr_fn(ocr_img))
        if control is None:
            return self._stop_unknown(bgr, "按钮缺失、重复或存在冲突提示")
        label, (bx, by, bw, bh) = control
        if not (0 <= bx < bx + bw <= ocr_w and 0 <= by < by + bh <= ocr_h):
            return self._stop_unknown(bgr, "按钮识别框越界")
        if label == "等待中":
            self._logger.info("启动器显示「等待中」，等待「开始游戏」出现。")
            return False

        if self._find_window(self._process_names) != win:
            return self._stop_unknown(bgr, "启动器窗口已变化")
        fresh = self._capture(win.hwnd)
        if fresh is None or fresh.shape != bgr.shape:
            return self._stop_unknown(bgr, "无法复核前台窗口或尺寸已变化")
        x0, x1 = int(bx * orig_w / ocr_w), round((bx + bw) * orig_w / ocr_w)
        y0, y1 = int(by * orig_h / ocr_h), round((by + bh) * orig_h / ocr_h)
        if not np.array_equal(bgr[y0:y1, x0:x1], fresh[y0:y1, x0:x1]):
            return self._stop_unknown(fresh, "按钮区域已变化")
        confirm = cv2.resize(fresh, (ocr_w, ocr_h), interpolation=cv2.INTER_AREA)
        if _launcher_control(self._ocr_fn(confirm)) != control:
            return self._stop_unknown(fresh, "两帧按钮识别结果不一致")
        if self._find_window(self._process_names) != win:
            return self._stop_unknown(fresh, "复核后窗口已变化")
        final = self._capture(win.hwnd)
        if final is None or final.shape != fresh.shape:
            return self._stop_unknown(fresh, "点击前窗口失焦或尺寸已变化")
        # A modal may appear outside the button while the second OCR call runs.
        if not np.array_equal(fresh, final):
            return self._stop_unknown(final, "点击前画面已变化")

        cx = min(x1 - 1, round((bx + bw / 2) * orig_w / ocr_w))
        cy = min(y1 - 1, round((by + bh / 2) * orig_h / ocr_h))
        self._stopped = True
        if not self._click(win.hwnd, cx, cy):
            return self._stop_unknown(final, "按钮被遮挡或窗口已失焦")
        self._logger.info("已向启动器发送启动点击，等待游戏窗口就绪。")
        return True

    def _stop_unknown(self, frame: np.ndarray, reason: str) -> bool:
        self._stopped = True
        self._logger.warning("%s，停止自动点击，请手动启动。", reason)
        directory = Path("debug")
        directory.mkdir(parents=True, exist_ok=True)
        ok, png = cv2.imencode(".png", frame)
        if not ok:
            raise RuntimeError("启动器调试截图编码失败")
        (directory / f"launcher_unknown_{time.time_ns()}.png").write_bytes(png.tobytes())
        return False
