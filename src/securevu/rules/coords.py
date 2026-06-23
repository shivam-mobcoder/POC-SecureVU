"""Scale zone polygons between native stream and analytics canvas resolution."""

from __future__ import annotations

from typing import Any


def scale_point(pt: list[int] | tuple[int, int], src_wh: tuple[int, int], dst_wh: tuple[int, int]) -> list[int]:
    src_w, src_h = src_wh
    dst_w, dst_h = dst_wh
    if src_w == dst_w and src_h == dst_h:
        return [int(pt[0]), int(pt[1])]
    x = int(round(pt[0] * dst_w / src_w))
    y = int(round(pt[1] * dst_h / src_h))
    return [x, y]


def scale_polygon(
    points: list[list[int]],
    src_wh: tuple[int, int],
    dst_wh: tuple[int, int],
) -> list[list[int]]:
    return [scale_point(pt, src_wh, dst_wh) for pt in points]


def scale_camera_zones(
    camera_config: dict[str, Any],
    src_wh: tuple[int, int],
    dst_wh: tuple[int, int],
) -> dict[str, Any]:
    if src_wh == dst_wh:
        return camera_config

    scaled = dict(camera_config)
    scaled["zones"] = [
        {
            **zone,
            "points": scale_polygon(zone.get("points", []), src_wh, dst_wh),
        }
        for zone in camera_config.get("zones", [])
    ]

    crowd_roi = dict(camera_config.get("crowd_roi") or {})
    if crowd_roi.get("points"):
        crowd_roi["points"] = scale_polygon(crowd_roi["points"], src_wh, dst_wh)
    scaled["crowd_roi"] = crowd_roi

    scaled["dwell_zones"] = [
        {
            **zone,
            "points": scale_polygon(zone.get("points", []), src_wh, dst_wh),
        }
        for zone in camera_config.get("dwell_zones", [])
    ]

    scaled["presence_regions"] = [
        {
            **region,
            "points": scale_polygon(region.get("points", []), src_wh, dst_wh),
        }
        for region in camera_config.get("presence_regions", [])
    ]

    scaled["line_cross"] = [
        {
            **line,
            "start": scale_point(line.get("start", [0, 0]), src_wh, dst_wh),
            "end": scale_point(line.get("end", [100, 100]), src_wh, dst_wh),
        }
        for line in camera_config.get("line_cross", [])
    ]
    return scaled
