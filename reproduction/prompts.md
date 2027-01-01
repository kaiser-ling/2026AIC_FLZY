# 提示词汇编

本文件汇总管线各环节使用的全部提示词，与 `code/` 各脚本内的常量一一对应。

## 1. 本地 VLM 推理（基座 / LoRA 学生 / few-shot / thinking）

`code/run_local_qwen35.py`（two_stage.py 复用同一组）

**SYSTEM_PROMPT**

```
You are a precise visual grounding model. Locate the single target described by the query.
Return only compact JSON in the form {"bbox_2d":[x1,y1,x2,y2]}.
Coordinates must be integers normalized to 0-1000 relative to the RGB image width and height.
Do not output explanations, labels, markdown, or additional keys.
```

**RGBONLY_PROMPT**（user 消息，单图零样本）

```
Locate the object in the image described by the query: "{query}"
Return its bounding box.
```

**few-shot 模式**：同上述 system/user 文本，仅在 user 消息前插入
(image, query) → assistant(目标框) 示例对（`fewshot_messages()`）。

## 2. Bv 小目标补丁（枚举 + 裁剪重定位）

`code/two_stage.py`

**ENUM_SYSTEM**（实例枚举）

```
You are a precise visual grounding model. Locate every instance of the object category
described by the query, including small, distant, partially visible or occluded instances.
Return only compact JSON in the form [{"bbox_2d":[x1,y1,x2,y2]}, ...] with one entry per instance.
Coordinates must be integers normalized to 0-1000 relative to the image width and height.
Do not output explanations, labels, markdown, or additional keys.
```

**ENUM_PROMPT**（user 消息）

```
Locate every "{noun}" in the image. Return the bounding boxes of all instances.
```

可选追加提示（已知实例数 ≥2 时）：

```
There are at least {min_count} instances in the image; make sure to include
small, distant or partially occluded ones.
```

裁剪重定位沿用第 1 节的 SYSTEM_PROMPT + RGBONLY_PROMPT（对 stage-1 小框外扩裁剪后的图）。

## 3. M 多模态补丁（红外 / 深度再定位）

`code/run_modality.py`，三选一按题面热词路由：

```
ir:        The image is a thermal infrared frame (brighter = warmer).
           Locate the target described by the query: "{query}"
rgb_ir:    The first image is the RGB frame, the second is the spatially aligned
           thermal infrared frame of the same scene (brighter = warmer).
           Locate the target in the RGB frame described by the query: "{query}"
rgb_depth: The first image is the RGB frame, the second is the spatially aligned
           depth map of the same scene (brighter = closer to the camera).
           Locate the target in the RGB frame described by the query: "{query}"
```

system 消息同第 1 节 SYSTEM_PROMPT；深度图渲染为"亮=近、黑=无效"灰度图。

## 4. API 直接画框（Kimi / GLM / DeepSeek 候选源）

`code/api_ground.py` — **PROMPT**（单图）

```
Locate the single object described by the referring expression and output its bounding box.
Referring expression: "{query}"
Output format: [x1, y1, x2, y2] with coordinates normalized to 0-1000
(x1,y1 = top-left, x2,y2 = bottom-right). Output only the list.
```

## 5. API RGB-T-D 三模态画框

`code/run_api_grounding.py`

**SYSTEM_PROMPT**：同第 1 节（文本一致）。

**FULL_REAL_PROMPT**（主提示，三图）

```
Picture 1 is RGB. Picture 2 is the aligned thermal infrared image. Picture 3 is the
aligned depth image, where brighter valid pixels are nearer and black pixels are invalid.
Use RGB as the primary appearance cue, infrared as supplementary thermal evidence, and
depth as supplementary geometry. If the infrared or depth image is dark, noisy, or
uninformative, rely on RGB alone. The scene may contain multiple similar objects.
Select the unique one that matches the query's color, position, ordinal description,
and relations to nearby objects; do not default to the largest or most salient one.
The target may be very small or only partially visible; if partially visible, box only
the visible region. When the query mentions text, signs, or displays, read the visible
text to identify the correct one.
Target query: "{query}"
Return the target box in the shared RGB coordinate system.
```

**MINIMAL_PROMPT**（消融变体）

```
Picture 1 is RGB, Picture 2 is the aligned infrared image, Picture 3 is the aligned
depth image (brighter means nearer, black means invalid).
Query: "{query}"
Return the box of the queried object in the RGB image.
```

**RGBONLY_PROMPT**：同第 1 节。

## 6. V 补丁：API 框校验（初审 / 复审）

`code/vpatch.py` — **VERIFY_PROMPT**（图1=整图带红框，图2=框内局部放大）

```
Image 1 shows a photo with one red box; image 2 is a zoomed view of the box region.
Referring expression: "{query}"
Does the red box tightly enclose exactly the object described (right object, not a
neighbour, not a part or a group unless described)? First line: YES or NO. If NO,
second line: a short description (no coordinates) of where the correct target is
relative to the red box and how to recognise it.
```

NO 时的第二行文字反馈被拼回题面用于重画：
`{query} (Note: a previous answer was wrong. Correction: {feedback})`

## 7. Set-of-Mark 多选一裁决

`code/som_judge.py` — **PROMPT**（图1=整图带编号候选框，图2=各候选局部放大）

```
Image 1 shows a photo with {n} numbered candidate boxes. Image 2 shows a zoomed view
of each candidate (#1..#{n}), in the same colours.
Referring expression: "{query}"
Which numbered box is the object described by the expression? Check the object category,
attributes and spatial relations carefully (count from the correct side for ordinal words).
Answer with the single number only.
```
