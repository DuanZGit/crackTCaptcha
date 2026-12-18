# 图标点击（icon_click）

## 流程

支持两种提示来源：

### 2.0 图标条（`ins_elem_cfg`）

1. `prehandle` 返回 `ins_elem_cfg`（通常是一个 170×50 的提示条）与 `sprite_url`
2. 下载背景（`img_index=1`）和提示条（`img_index=0`），按空白列把提示条切成 N 个图标
3. `ddddocr` 在背景上检测候选图标 bbox，二值化成 mask
4. 对每个提示图标尝试 0–350° 旋转，与候选 mask 计算 IoU，贪心不重复分配
5. 按提示顺序生成点击轨迹并提交

背景里的图标通常相对提示图标旋转了约 45°，直接做 NCC 相似度会失配，因此用旋转容差的二值 IoU。

### 旧版 `fg_elem_list`

1. `prehandle` 在 `fg_elem_list` 中返回 N 个提示图标
2. 下载背景 + sprite，逐个裁出提示图标
3. `ddddocr` 在背景上检测候选图标的 bbox
4. 把每个提示图标与候选 bbox 做归一化相关匹配，选中得分最高的
5. 按提示顺序生成点击轨迹
6. 按顺序提交点击坐标

## 依赖

需要可选 extra `icon-click`（引入 `ddddocr` + `onnxruntime`）：

```bash
uv add "crack-tcaptcha[icon-click]"
# 或在项目内开发时
uv sync --extra icon-click
```

## Answer 格式

```json
[
  {"elem_id": 1, "type": "DynAnswerType_POS", "data": "120,80"},
  {"elem_id": 2, "type": "DynAnswerType_POS", "data": "300,200"},
  {"elem_id": 3, "type": "DynAnswerType_POS", "data": "450,150"}
]
```

## 注意事项

- `elem_id` 必须按提示图标的原始顺序（1, 2, 3…）提交
- `ddddocr` 的 detection 返回 bbox 在某些场景下会漏检，保底策略是放宽阈值后重试
- 滑块 `fg_elem_list` 里可能同时包含背景条、可拖动块、滑轨，`slide.py` 会优先选带 `move_cfg` 且 `type != "slider"` 的元素，而不是盲取第一个
- 与 [word_click](word-click.md) 的区别：icon_click 的提示是 sprite 图像，word_click 的提示是 `instruction` 里的文字
