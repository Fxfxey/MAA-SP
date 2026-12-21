"""Unit tests for coordinate mapping and resolution validation."""

from __future__ import annotations

import pytest

from agent.core.coords import (
    Point,
    Rect,
    ResolutionError,
    legacy_1080p_to_pipeline_720p,
    pipeline_720p_to_client,
    scale_point,
    scale_rect,
    validate_client_resolution,
)


def test_validate_client_resolution_accepts_16_9() -> None:
    assert validate_client_resolution(1920, 1080) == (1920, 1080)
    assert validate_client_resolution(1280, 720) == (1280, 720)
    assert validate_client_resolution(2560, 1440) == (2560, 1440)


@pytest.mark.parametrize(
    ("width", "height"),
    [
        (0, 0),
        (1920, 0),
        (800, 600),
        (1920, 1200),
        (1600, 1080),
    ],
)
def test_validate_client_resolution_rejects_invalid(width: int, height: int) -> None:
    with pytest.raises(ResolutionError):
        validate_client_resolution(width, height)


def test_legacy_1080p_to_pipeline_720p() -> None:
    assert legacy_1080p_to_pipeline_720p(Point(1920, 1080)) == Point(1279, 719)
    assert legacy_1080p_to_pipeline_720p(Point(960, 540)) == Point(640, 360)


def test_pipeline_720p_to_client() -> None:
    assert pipeline_720p_to_client(Point(640, 360), (1920, 1080)) == Point(960, 540)
    assert pipeline_720p_to_client(Point(640, 360), (2560, 1440)) == Point(1280, 720)


def test_scale_point_invalid_size_raises() -> None:
    with pytest.raises(ResolutionError):
        scale_point(Point(10, 10), src_size=(0, 720), dst_size=(1280, 720))


def test_scale_rect_and_clamp() -> None:
    scaled = scale_rect(
        Rect(100, 200, 300, 150),
        src_size=(1920, 1080),
        dst_size=(1280, 720),
    )
    assert scaled == Rect(67, 133, 200, 100)
    assert scaled.as_tuple() == (67, 133, 200, 100)
