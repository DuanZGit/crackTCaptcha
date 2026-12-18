"""Legacy icon_click pipeline: fg_elem_list-based character click via ddddocr."""

from __future__ import annotations

import io
import json
import logging

from PIL import Image

from crack_tcaptcha.client import TCaptchaClient
from crack_tcaptcha.exceptions import SolveError
from crack_tcaptcha.models import PrehandleResp, VerifyResp
from crack_tcaptcha.pipelines._common import finish_with_verify
from crack_tcaptcha.pow import solve_pow
from crack_tcaptcha.tdc.provider import TDCProvider
from crack_tcaptcha.trajectory import generate_click_trajectory, merge_trajectories

log = logging.getLogger(__name__)


def _hint_images_from_ins(pre: PrehandleResp, fg_bytes: bytes) -> list[bytes]:
    """Crop hint icons from the fg sprite using ``ins_elem_cfg``."""
    fg_img = Image.open(io.BytesIO(fg_bytes))
    crops: list[bytes] = []
    for elem in pre.ins_elem_cfg:
        px, py = elem.sprite_pos
        pw, ph = elem.size_2d
        crop = fg_img.crop((px, py, px + pw, py + ph))
        buf = io.BytesIO()
        crop.save(buf, "PNG")
        crops.append(buf.getvalue())
    if len(crops) == 1:
        # A single ins_elem_cfg entry usually describes the whole hint strip
        # (e.g. 170x50 with 3 icons); split it by blank columns.
        from crack_tcaptcha._legacy.icon_match import split_hint_strip

        split = split_hint_strip(crops[0])
        if split:
            return split
    return crops


def solve_one_attempt(
    client: TCaptchaClient,
    pre: PrehandleResp,
    tdc_provider: TDCProvider,
) -> VerifyResp:
    """Execute one icon_click attempt. Raises SolveError when hints missing."""
    if not pre.fg_elem_list and not pre.ins_elem_cfg:
        raise SolveError("icon_click: prehandle has no fg_elem_list")

    bg_bytes = client.get_image(pre.bg_elem_cfg.img_url)

    if pre.ins_elem_cfg:
        # 2.0 icon-click: hints live in a sprite strip described by
        # ins_elem_cfg / sprite_url; background icons are rotated.
        sprite_url = pre.sprite_url or client.get_fg_image_url(pre.bg_elem_cfg.img_url)
        fg_bytes = client.get_image(sprite_url)
        hint_images = _hint_images_from_ins(pre, fg_bytes)
        try:
            from crack_tcaptcha._legacy.icon_match import match_icons_rotated
        except ImportError as e:
            raise SolveError("icon_click requires ddddocr: `uv sync --extra icon-click`") from e
        click_coords = match_icons_rotated(bg_bytes, hint_images)
        expected = len(hint_images)
    else:
        fg_url = client.get_fg_image_url(pre.bg_elem_cfg.img_url)
        fg_bytes = client.get_image(fg_url)

        # Crop each hint icon from the fg sprite for matching.
        fg_img = Image.open(io.BytesIO(fg_bytes))
        hint_images = []
        for elem in pre.fg_elem_list:
            px, py = elem.sprite_pos
            pw, ph = elem.size_2d
            crop = fg_img.crop((px, py, px + pw, py + ph))
            buf = io.BytesIO()
            crop.save(buf, "PNG")
            hint_images.append(buf.getvalue())

        # ddddocr-based matcher lives in the legacy solver module. Import lazily
        # so the package still loads when ddddocr is not installed.
        try:
            from crack_tcaptcha._legacy.icon_match import match_icons
        except ImportError as e:
            raise SolveError("icon_click requires ddddocr: `uv sync --extra icon-click`") from e

        click_coords = match_icons(bg_bytes, hint_images)
        expected = len(pre.fg_elem_list)

    if len(click_coords) != expected:
        raise SolveError(f"icon_click expected {expected} matches, got {len(click_coords)}")

    pow_answer, pow_calc_time = solve_pow(
        pre.pow_cfg.prefix,
        pre.pow_cfg.target_md5,
        min_ms=300,
        max_ms=500,
    )

    # Answer format aligned with tx-word reference: elem_id is a 1-based
    # sequence index (not the elem_id from prehandle), type is POS, data
    # is the click center coord string "x,y".
    ans_list = [
        {
            "elem_id": i + 1,
            "type": "DynAnswerType_POS",
            "data": f"{cx},{cy}",
        }
        for i, (cx, cy) in enumerate(click_coords)
    ]
    ans = json.dumps(ans_list)

    traj_segments = []
    prev_x, prev_y = 0, 0
    for cx, cy in click_coords:
        traj_segments.append(generate_click_trajectory(prev_x, prev_y, cx, cy))
        prev_x, prev_y = cx, cy
    combined = merge_trajectories(traj_segments)
    combined = combined.model_copy(update={"kind": "click"})

    return finish_with_verify(
        client,
        pre,
        tdc_provider,
        ans_json=ans,
        pow_answer=pow_answer,
        pow_calc_time=pow_calc_time,
        trajectory=combined,
    )


__all__ = ["solve_one_attempt"]
