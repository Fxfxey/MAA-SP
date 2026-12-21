"""Coordinate mapping and resolution validation utilities.

Pipeline assets use 1280x720 as the canonical base resolution, while legacy
algorithms ported from silverpalace-auto operate in 1920x1080 client pixels.
"""

from __future__ import annotations

from dataclasses import dataclass

PIPELINE_BASE_SIZE: tuple[int, int] = (1280, 720)
LEGACY_BASE_SIZE: tuple[int, int] = (1920, 1080)
TARGET_ASPECT_RATIO: float = 16.0 / 9.0


class ResolutionError(ValueError):
    """Raised when the game client resolution is invalid or unsupported."""


@dataclass(frozen=True, slots=True)
class Point:
    """2D integer pixel coordinate."""

    x: int
    y: int


@dataclass(frozen=True, slots=True)
class Rect:
    """Axis-aligned rectangle represented as (x, y, width, height)."""

    x: int
    y: int
    width: int
    height: int

    def as_tuple(self) -> tuple[int, int, int, int]:
        return (self.x, self.y, self.width, self.height)


def validate_client_resolution(
    width: int,
    height: int,
    *,
    min_width: int = 1280,
    min_height: int = 720,
    aspect_tolerance: float = 0.02,
) -> tuple[int, int]:
    """Validate that the client area is non-minimized and matches 16:9."""
    if width <= 0 or height <= 0:
        raise ResolutionError(f"游戏窗口客户区尺寸无效 ({width}x{height})，可能已被最小化")
    if width < min_width or height < min_height:
        raise ResolutionError(
            f"游戏窗口分辨率过小 ({width}x{height})，请调整至至少 {min_width}x{min_height}"
        )
    ratio = width / height
    if abs(ratio - TARGET_ASPECT_RATIO) > aspect_tolerance:
        raise ResolutionError(
            f"游戏窗口纵横比非 16:9 ({width}x{height}, 比例 {ratio:.3f})，"
            "请在游戏内切换为 16:9 分辨率"
        )
    return (width, height)


def scale_point(
    point: Point,
    *,
    src_size: tuple[int, int],
    dst_size: tuple[int, int],
    clamp: bool = True,
) -> Point:
    """Scale an integer coordinate from src_size to dst_size."""
    src_w, src_h = src_size
    dst_w, dst_h = dst_size
    if src_w <= 0 or src_h <= 0 or dst_w <= 0 or dst_h <= 0:
        raise ResolutionError(f"坐标换算尺寸必须为正数: src={src_size}, dst={dst_size}")

    x = round(point.x * dst_w / src_w)
    y = round(point.y * dst_h / src_h)
    if clamp:
        x = max(0, min(dst_w - 1, x))
        y = max(0, min(dst_h - 1, y))
    return Point(x=x, y=y)


def scale_rect(
    rect: Rect,
    *,
    src_size: tuple[int, int],
    dst_size: tuple[int, int],
) -> Rect:
    """Scale a (x, y, w, h) ROI from src_size to dst_size and clamp inside dst_size."""
    src_w, src_h = src_size
    dst_w, dst_h = dst_size
    if src_w <= 0 or src_h <= 0 or dst_w <= 0 or dst_h <= 0:
        raise ResolutionError(f"ROI 换算尺寸必须为正数: src={src_size}, dst={dst_size}")
    if rect.width <= 0 or rect.height <= 0:
        raise ValueError(f"ROI 宽高必须为正数: {rect}")

    x = max(0, min(dst_w - 1, round(rect.x * dst_w / src_w)))
    y = max(0, min(dst_h - 1, round(rect.y * dst_h / src_h)))
    w = max(1, min(dst_w - x, round(rect.width * dst_w / src_w)))
    h = max(1, min(dst_h - y, round(rect.height * dst_h / src_h)))
    return Rect(x=x, y=y, width=w, height=h)


def legacy_1080p_to_pipeline_720p(point: Point) -> Point:
    """Convert a 1920x1080 coordinate to MaaFramework 1280x720 base space."""
    return scale_point(point, src_size=LEGACY_BASE_SIZE, dst_size=PIPELINE_BASE_SIZE)


def pipeline_720p_to_client(point: Point, client_size: tuple[int, int]) -> Point:
    """Convert a 1280x720 coordinate to actual validated client pixel coordinates."""
    validate_client_resolution(client_size[0], client_size[1])
    return scale_point(point, src_size=PIPELINE_BASE_SIZE, dst_size=client_size)
