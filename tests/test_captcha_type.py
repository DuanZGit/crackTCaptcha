"""Tests for captcha_type.classify."""

from __future__ import annotations

from crack_tcaptcha.captcha_type import classify


def _base() -> dict:
    return {
        "instruction": "请依次点击：蹦 驰 摆",
        "bg_elem_cfg": {"click_cfg": {"data_type": ["DynAnswerType_POS"]}},
    }


def test_word_click_inline_chars():
    cls = classify(_base())
    assert cls.captcha_type == "word_click"


def test_icon_click_ins_elem_strip():
    dyn = {
        "instruction": "请依次点击：",
        "bg_elem_cfg": {"click_cfg": {"data_type": ["DynAnswerType_POS"]}},
        "ins_elem_cfg": [{"id": 1, "sprite_pos": [0, 0], "size_2d": [170, 50]}],
        "sprite_url": "/cap_union_new_getcapbysig?img_index=0",
    }
    cls = classify(dyn)
    assert cls.captcha_type == "icon_click"
    assert cls.matched_rule == "icon_click_ins_elem"


def test_legacy_icon_click_fg_list():
    dyn = _base()
    dyn["fg_elem_list"] = [{"elem_id": 1}]
    cls = classify(dyn)
    assert cls.captcha_type == "icon_click"
    assert cls.matched_rule == "icon_click_pos"
