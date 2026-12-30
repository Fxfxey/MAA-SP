"""Real-capture MaaFramework TemplateMatch and PP-OCR recognition tests.

Automatically skips in CI when gitignored ``docs/captures/`` screenshots are absent.
Runs ``MaaFramework`` inside a dedicated spawned child worker process so it never
collides with ``MaaAgentServer`` loaded by unit tests in the parent pytest process,
and copies ``assets/resource/`` + standard PP-OCR weights into a temporary directory
only (never modifying git-tracked ``assets/``).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CAPTURES_DIR = REPO_ROOT / "docs" / "captures"
ASSETS_RESOURCE_DIR = REPO_ROOT / "assets" / "resource"
OCR_REQUIRED_FILES: tuple[str, ...] = ("det.onnx", "rec.onnx", "keys.txt")
PIPELINE_SIZE: tuple[int, int] = (1280, 720)
_IPC_PREFIX = "__MAA_IPC__:"

pytestmark = pytest.mark.skipif(
    not CAPTURES_DIR.exists(),
    reason="Local docs/captures not present in CI",
)


@dataclass(frozen=True, slots=True)
class RecognitionSummary:
    """Serialized recognition outcome returned from the MaaFramework worker."""

    hit: bool
    text: str
    score: float | None
    box: list[int] | None


def _find_local_ocr_dir() -> Path | None:
    candidates = (
        REPO_ROOT / "assets" / "resource" / "model" / "ocr",
        REPO_ROOT / "install" / "resource" / "model" / "ocr",
        REPO_ROOT / "MaaEnd" / "resource" / "model" / "ocr",
    )
    for directory in candidates:
        if directory.is_dir() and all((directory / f).is_file() for f in OCR_REQUIRED_FILES):
            return directory
    return None


@lru_cache(maxsize=1)
def _load_merged_pipeline() -> dict[str, dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    pipeline_dir = ASSETS_RESOURCE_DIR / "pipeline"
    for json_file in sorted(pipeline_dir.rglob("*.json")):
        data = json.loads(json_file.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            for node_name, node_body in data.items():
                if isinstance(node_body, dict):
                    merged[node_name] = node_body
    return merged


class _SubprocessMaaHarness:
    """Client managing one persistent spawned MaaFramework worker process."""

    def __init__(self, bundle_dir: Path, *, has_ocr: bool) -> None:
        self.has_ocr = has_ocr
        env = dict(os.environ)
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        self._proc = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "--worker", str(bundle_dir)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
        self._startup_lines: list[str] = []
        ready = self._read_message()
        if not ready.get("ok"):
            raise RuntimeError(
                f"MaaFramework worker startup failed: {ready}; stdout={self._startup_lines}"
            )

    def _read_message(self) -> dict[str, Any]:
        assert self._proc.stdout is not None
        assert self._proc.stderr is not None
        while True:
            line = self._proc.stdout.readline()
            if not line:
                rc = self._proc.wait(timeout=5)
                err_out = self._proc.stderr.read()
                raise RuntimeError(
                    f"MaaFramework worker terminated unexpectedly (rc={rc}). "
                    f"stdout={self._startup_lines!r}, stderr={err_out!r}"
                )
            if line.startswith(_IPC_PREFIX):
                return json.loads(line[len(_IPC_PREFIX) :])
            self._startup_lines.append(line.rstrip())

    def _request(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert self._proc.stdin is not None
        self._proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self._proc.stdin.flush()
        resp = self._read_message()
        if not resp.get("ok"):
            raise RuntimeError(f"MaaFramework worker error: {resp.get('error', resp)}")
        return resp

    def recognize_node(self, node_name: str, capture_name: str) -> RecognitionSummary:
        resp = self._request({"cmd": "recognize", "node": node_name, "capture": capture_name})
        return RecognitionSummary(
            hit=bool(resp["hit"]),
            text=str(resp.get("text", "")),
            score=float(resp["score"]) if resp.get("score") is not None else None,
            box=list(resp["box"]) if resp.get("box") is not None else None,
        )

    def diagnose_ocr(
        self,
        capture_name: str,
        roi: tuple[int, int, int, int],
    ) -> list[tuple[str, list[int], float]]:
        resp = self._request({"cmd": "diagnose_ocr", "capture": capture_name, "roi": list(roi)})
        return [(str(t), list(b), float(s)) for t, b, s in resp.get("items", [])]

    def close(self) -> None:
        if self._proc.poll() is None:
            if self._proc.stdin is not None and not self._proc.stdin.closed:
                try:
                    self._proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                    self._proc.stdin.flush()
                except OSError:
                    self._proc.kill()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=5)


@pytest.fixture(scope="module")
def maa_harness(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_SubprocessMaaHarness]:
    bundle_dir = tmp_path_factory.mktemp("maa_capture_bundle") / "resource"
    shutil.copytree(ASSETS_RESOURCE_DIR, bundle_dir)

    ocr_src = _find_local_ocr_dir()
    has_ocr = False
    if ocr_src is not None:
        ocr_dst = bundle_dir / "model" / "ocr"
        ocr_dst.mkdir(parents=True, exist_ok=True)
        for filename in OCR_REQUIRED_FILES:
            shutil.copy2(ocr_src / filename, ocr_dst / filename)
        has_ocr = True

    harness = _SubprocessMaaHarness(bundle_dir, has_ocr=has_ocr)
    try:
        yield harness
    finally:
        harness.close()


TEMPLATE_MATCH_CASES: list[tuple[str, str, bool]] = [
    ("cap_001.png", "CommonClickCloseButton", True),
    ("cap_014.png", "CommonClickCloseButton", False),
    ("cap_006.png", "CommonClickHomeButton", True),
    ("cap_026.png", "CommonClickHomeButton", True),
    ("cap_001.png", "CommonClickHomeButton", False),
    ("cap_014.png", "CommonClickHomeButton", False),
    ("cap_001.png", "SceneInMenu", True),
    ("cap_006.png", "SceneInMenu", False),
    ("cap_014.png", "SceneInMenu", False),
    ("cap_027.png", "DetectivePassSwitchToChronicle", True),
    ("cap_001.png", "DetectivePassSwitchToChronicle", False),
    ("cap_026.png", "DetectivePassSwitchToRecord", True),
    ("cap_001.png", "DetectivePassSwitchToRecord", False),
    ("cap_015.png", "CoffeeShopPressInteractF", True),
    ("cap_014.png", "CoffeeShopPressInteractF", False),
    ("cap_031.png", "CityRoamingClaimProgressGift", True),
    ("cap_023.png", "CityRoamingClaimProgressGift", True),
    ("cap_007.png", "CityRoamingClaimProgressGift", False),
    ("cap_022.png", "CityRoamingClaimProgressGift", False),
    ("cap_041.png", "CityRoamingClaimProgressGift", False),
]


@pytest.mark.parametrize(
    ("capture_name", "node_name", "expected_hit"),
    TEMPLATE_MATCH_CASES,
)
def test_template_match_nodes_on_real_captures(
    maa_harness: _SubprocessMaaHarness,
    capture_name: str,
    node_name: str,
    expected_hit: bool,
) -> None:
    pipeline = _load_merged_pipeline()
    assert node_name in pipeline, f"Pipeline node missing: {node_name}"

    summary = maa_harness.recognize_node(node_name, capture_name)
    node_roi = pipeline[node_name].get("recognition", {}).get("param", {}).get("roi")
    assert summary.hit is expected_hit, (
        f"{capture_name} | {node_name}: expected hit={expected_hit}, "
        f"got hit={summary.hit}, score={summary.score}, roi={node_roi}"
    )


OCR_PIPELINE_CASES: list[tuple[str, str, str]] = [
    ("cap_001.png", "__RealEstateMenuLabel", "地产"),
    ("cap_067.png", "RealEstateClickReportOneKeyAssist", "一键协助"),
    ("cap_073.png", "GiftCharacterClickProfileGift", "赠礼"),
    ("cap_014.png", "__SceneWorldHud", "功能轮盘"),
    ("cap_015.png", "__SceneWorldHud", "功能轮盘"),
    ("cap_001.png", "__DetectivePassMenuLabel", "侦探行令"),
    ("cap_001.png", "__SceneOpenCityTrendsFromMenu", "城中动向"),
    ("cap_001.png", "__CityRoamingMenuLabel", "待办事项"),
    ("cap_010.png", "__CityRoamingTrainingTitle", "历练"),
    ("cap_051.png", "__CityRoamingTab", "城中漫游"),
    ("cap_001.png", "GiftCharacterOpenFromMenu", "同谋"),
    ("cap_006.png", "RealEstateInPage", "城市地产"),
    ("cap_006.png", "RealEstateClickClaimable", "当前可领取"),
    ("cap_011.png", "RealEstateConfirmClaimed", "可领取收益"),
    ("cap_012.png", "RealEstateInAssistOverview", "协助总览"),
    ("cap_012.png", "RealEstateAssistFull", "已达到协助上限"),
    ("cap_013.png", "CoffeeShopMapFastTravel", "快速移动"),
    ("cap_016.png", "CoffeeShopInMenu", "日常营业"),
    ("cap_017.png", "CardGameMapFastTravel", "快速移动"),
    ("cap_018.png", "CardGameInMain", "挑战"),
    ("cap_019.png", "RealEstateAssistReportPopup", "协助报告"),
    ("cap_019.png", "RealEstateClickReportOneKeyAssist", "一键协助"),
    ("cap_020.png", "SceneWaitLoadingExit", "%"),
    ("cap_021.png", "SceneClaimMonthlyCard", "点击领取"),
    ("cap_022.png", "__CityRoamingTaskRowLabel", "领取"),
    ("cap_024.png", "RealEstateClickClaimable", "已达上限"),
    ("cap_025.png", "RealEstateAssistReportPopup", "协助报告"),
    ("cap_025.png", "RealEstateClickReportOneKeyAssist", "一键协助"),
    ("cap_026.png", "DetectivePassClaimChronicle", "一键收取"),
    ("cap_026.png", "DetectivePassSwitchWeekly", "本周纪事"),
    ("cap_026.png", "DetectivePassSwitchSeason", "本期纪事"),
    ("cap_027.png", "DetectivePassClaimRecord", "一键收取"),
    ("cap_032.png", "GiftCharacterInProfile", "侧写"),
    ("cap_032.png", "GiftCharacterClickSummon", "唤至身旁"),
    ("cap_033.png", "GiftCharacterPressInteract", "互动"),
    ("cap_034.png", "GiftCharacterSelectGiveGift", "赠送礼物"),
    ("cap_036.png", "GiftCharacterInGiftUI", "赠送礼物"),
    ("cap_036.png", "GiftCharacterSelectFirstGift", "请选择要赠送的礼物"),
    ("cap_037.png", "GiftCharacterConfirmSend", "赠送"),
    ("cap_039.png", "SceneCloseRewardPopup", "点击空白区域关闭"),
    ("cap_040.png", "SceneCloseRewardPopup", "点击空白区域关闭"),
    ("cap_075.png", "TrainingSelectCategory", "日常筹备"),
    ("cap_076.png", "TrainingSelectStage", "燃烧实验"),
    ("cap_078.png", "TrainingSelectStage", "狼王的狩猎"),
    ("cap_081.png", "TrainingSelectStage", "永恒与瞬息"),
    ("cap_081.png", "TrainingSelectDifficulty", "60"),
]


@pytest.mark.parametrize(
    ("frame", "expected"),
    [
        ("start", (True, True, True, True, False)),
        ("active", (True, True, True, False, False)),
        ("attack", (True, True, True, False, False)),
        ("overworld", (False, False, False, False, False)),
        ("claim", (False, False, False, False, True)),
    ],
)
def test_training_combat_recording(maa_harness, frame, expected):
    capture = f"training_combat_{frame}.png"
    if not maa_harness.has_ocr or not (CAPTURES_DIR / capture).exists():
        pytest.skip("Local training combat recording and OCR required")
    nodes = ("Timer", "SkillKey", "Objective", "UltimateReady", "RewardTitle")
    results = tuple(
        maa_harness.recognize_node(f"__TrainingCombat{node}", capture).hit for node in nodes
    )
    assert results == expected


@pytest.mark.parametrize(
    ("capture_name", "node_name", "expected_text"),
    OCR_PIPELINE_CASES,
)
def test_ocr_pipeline_nodes_on_real_captures(
    maa_harness: _SubprocessMaaHarness,
    capture_name: str,
    node_name: str,
    expected_text: str,
) -> None:
    if not maa_harness.has_ocr:
        pytest.skip("Local PP-OCR weights not available")

    pipeline = _load_merged_pipeline()
    assert node_name in pipeline, f"Pipeline node missing: {node_name}"

    summary = maa_harness.recognize_node(node_name, capture_name)
    if not summary.hit:
        raw_roi = pipeline[node_name].get("recognition", {}).get("param", {}).get("roi")
        roi_tuple = (
            (int(raw_roi[0]), int(raw_roi[1]), int(raw_roi[2]), int(raw_roi[3]))
            if isinstance(raw_roi, list) and len(raw_roi) == 4
            else (0, 0, PIPELINE_SIZE[0], PIPELINE_SIZE[1])
        )
        in_roi = maa_harness.diagnose_ocr(capture_name, roi_tuple)
        full_frame = maa_harness.diagnose_ocr(
            capture_name, (0, 0, PIPELINE_SIZE[0], PIPELINE_SIZE[1])
        )
        pytest.fail(
            f"{capture_name} | {node_name} FAILED "
            f"(expected {expected_text!r}, roi={list(roi_tuple)}).\n"
            f"  OCR inside ROI: {in_roi}\n"
            f"  OCR full frame: {full_frame}"
        )

    assert expected_text in summary.text, (
        f"{capture_name} | {node_name}: matched text {summary.text!r} does not contain "
        f"{expected_text!r}"
    )


def test_world_hud_when_ocr_merges_the_tab_key(maa_harness: _SubprocessMaaHarness) -> None:
    capture = "world_estate_failed.png"
    if not maa_harness.has_ocr or not (CAPTURES_DIR / capture).is_file():
        pytest.skip("Requires local estate failure capture and OCR models")

    legacy = maa_harness.diagnose_ocr(capture, (1130, 665, 135, 45))
    assert any("功能轮盘" in label and "Tab" in label for label, _, _ in legacy)
    for node in (
        "__SceneWorldCandidate",
        "__SceneEnterMenuPressEsc",
        "SceneRewardWorldReady",
        "LoginWorldReady",
        "CoffeeShopWaitOverworld",
        "CardGameWaitOverworld",
    ):
        assert maa_harness.recognize_node(node, capture).hit
        assert not maa_harness.recognize_node(node, "cap_001.png").hit
        assert not maa_harness.recognize_node(node, "cap_060.png").hit


def _emit_ipc(payload: dict[str, Any]) -> None:
    sys.stdout.write(_IPC_PREFIX + json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()


@pytest.mark.parametrize(
    ("capture", "expected"),
    [
        ("cap_052.png", "RewardInspectMailDisabled"),
        ("cap_057.png", "RewardInspectMailClaimable"),
        ("cap_053.png", "RewardInspectReputationClaimed"),
        ("cap_054.png", "RewardInspectReputationLocked"),
        ("cap_055.png", "RewardInspectAchievements"),
        ("cap_059.png", "RewardInspectAchievementsClaimable"),
        ("cap_001.png", None),
    ],
)
def test_reward_inspection_nodes(maa_harness, capture, expected):
    if not maa_harness.has_ocr or not (CAPTURES_DIR / capture).is_file():
        pytest.skip("Requires local captures and OCR models")
    nodes = _load_merged_pipeline()
    for name in nodes["RewardInspectEntry"]["next"]:
        assert nodes[name].get("action", {"type": "DoNothing"})["type"] == "DoNothing"
        if maa_harness.recognize_node(name, capture).hit:
            assert name == expected
            break
    else:
        assert expected is None


@pytest.mark.parametrize(
    ("capture", "node"),
    [
        ("cap_066.png", "RealEstateClickCompletedAssistBubble"),
        ("cap_067.png", "RealEstateClickReportOneKeyAssist"),
        ("cap_073.png", "GiftCharacterClickProfileGift"),
    ],
)
def test_multi_screen_daily_actions_replay(maa_harness, capture, node):
    if not maa_harness.has_ocr or not (CAPTURES_DIR / capture).is_file():
        pytest.skip("Requires local captures and OCR models")
    summary = maa_harness.recognize_node(node, capture)
    assert summary.hit, (capture, node)


def test_card_game_close_icon_on_real_match_capture(maa_harness):
    capture = "cap_071.png"
    if not (CAPTURES_DIR / capture).is_file():
        pytest.skip("Requires the local redvine match capture")
    assert maa_harness.recognize_node("CardGameCloseButton", capture).hit
    for other in ("cap_001.png", "cap_066.png", "cap_069.png", "cap_073.png"):
        assert not maa_harness.recognize_node("CardGameCloseButton", other).hit


def _run_worker(bundle_dir: Path) -> int:
    """Isolated MaaFramework worker process (never imports maa.agent.agent_server)."""
    import cv2
    import numpy as np
    from maa.context import Context
    from maa.controller import CustomController
    from maa.custom_action import CustomAction
    from maa.pipeline import JOCR, JRecognitionType
    from maa.resource import Resource
    from maa.tasker import Tasker

    @lru_cache(maxsize=64)
    def load_720p(filename: str) -> np.ndarray:
        path = CAPTURES_DIR / filename
        raw = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
        if raw is None:
            raise RuntimeError(f"Failed to decode capture PNG: {path}")
        if (raw.shape[1], raw.shape[0]) == PIPELINE_SIZE:
            return raw
        return cv2.resize(raw, PIPELINE_SIZE, interpolation=cv2.INTER_AREA)

    class _MemoryController(CustomController):
        def __init__(self) -> None:
            super().__init__()
            self._frame = np.zeros((PIPELINE_SIZE[1], PIPELINE_SIZE[0], 3), dtype=np.uint8)

        def _ok(self, *_args: object) -> bool:
            return True

        def request_uuid(self) -> str:
            return "maa-sp-real-capture-worker"

        def screencap(self) -> np.ndarray:
            return self._frame

        connect = start_app = stop_app = click = swipe = _ok
        touch_down = touch_move = touch_up = _ok
        click_key = input_text = key_down = key_up = _ok

    class _ProbeAction(CustomAction):
        def __init__(self) -> None:
            super().__init__()
            self.mode = "node"
            self.node_name = ""
            self.image: np.ndarray | None = None
            self.ocr_roi: tuple[int, int, int, int] = (0, 0, PIPELINE_SIZE[0], PIPELINE_SIZE[1])
            self.detail: Any = None

        def run(self, context: Context, argv: CustomAction.RunArg) -> CustomAction.RunResult:
            if self.image is None:
                self.detail = None
                return CustomAction.RunResult(success=False)
            if self.mode == "node":
                self.detail = context.run_recognition(self.node_name, self.image)
            else:
                self.detail = context.run_recognition_direct(
                    JRecognitionType.OCR,
                    JOCR(roi=self.ocr_roi),
                    self.image,
                )
            return CustomAction.RunResult(success=True)

    resource = Resource()
    resource.use_cpu()
    if not resource.post_bundle(bundle_dir).wait().succeeded:
        _emit_ipc({"ok": False, "error": f"post_bundle failed: {bundle_dir}"})
        return 1

    probe = _ProbeAction()
    if not resource.register_custom_action("__CaptureProbe", probe):
        _emit_ipc({"ok": False, "error": "register_custom_action failed"})
        return 1

    controller = _MemoryController()
    if not controller.post_connection().wait().succeeded:
        _emit_ipc({"ok": False, "error": "controller connect failed"})
        return 1

    tasker = Tasker()
    if not tasker.bind(resource, controller):
        _emit_ipc({"ok": False, "error": "tasker bind failed"})
        return 1

    probe_override = {
        "__CaptureProbeEntry": {
            "recognition": {"type": "DirectHit"},
            "action": {"type": "Custom", "param": {"custom_action": "__CaptureProbe"}},
        }
    }
    _emit_ipc({"ok": True, "status": "ready"})

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req = json.loads(line)
        cmd = req.get("cmd")
        if cmd == "quit":
            break
        try:
            frame = load_720p(str(req["capture"]))
            if cmd == "recognize":
                probe.mode = "node"
                probe.node_name = str(req["node"])
                probe.image = frame
                probe.detail = None
                job = tasker.post_task("__CaptureProbeEntry", probe_override).wait()
                detail = probe.detail
                if not job.succeeded or detail is None:
                    _emit_ipc({"ok": False, "error": f"recognition failed for {probe.node_name}"})
                    continue
                best = detail.best_result
                _emit_ipc(
                    {
                        "ok": True,
                        "hit": bool(detail.hit),
                        "text": str(getattr(best, "text", "")) if best is not None else "",
                        "score": (
                            float(getattr(best, "score", 0.0))
                            if best is not None and hasattr(best, "score")
                            else None
                        ),
                        "box": (
                            list(getattr(best, "box", []))
                            if best is not None and getattr(best, "box", None) is not None
                            else None
                        ),
                    }
                )
            elif cmd == "diagnose_ocr":
                raw_roi = req["roi"]
                probe.mode = "ocr_diag"
                probe.image = frame
                probe.ocr_roi = (
                    int(raw_roi[0]),
                    int(raw_roi[1]),
                    int(raw_roi[2]),
                    int(raw_roi[3]),
                )
                probe.detail = None
                tasker.post_task("__CaptureProbeEntry", probe_override).wait()
                detail = probe.detail
                items = (
                    [
                        [
                            str(getattr(item, "text", "")),
                            list(getattr(item, "box", [])),
                            float(getattr(item, "score", 0.0)),
                        ]
                        for item in detail.all_results
                    ]
                    if detail is not None
                    else []
                )
                _emit_ipc({"ok": True, "items": items})
            else:
                _emit_ipc({"ok": False, "error": f"unknown command: {cmd!r}"})
        except Exception as exc:
            _emit_ipc({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
    return 0


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        sys.exit(_run_worker(Path(sys.argv[2])))
    raise SystemExit("Usage: python test_real_captures.py --worker <bundle_dir>")
