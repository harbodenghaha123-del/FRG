# 实施计划

日期：2026-12-21。设计依据见 [design.md](design.md)。每一步都有单独的验收；上一步的图对不上时，不开始下一步。

本机路径：`C:\Users\ASUS\Desktop\FirstResearch\AttnDragPiecewise`。需要 GPU 的步骤在 Atlas 上执行，工程同步到 `/home2/denghaobo/projects/AttnDragPiecewise`。权重继续用 `/sharefiles4/denghaobo/models/AttnDragFrontier/`。

开发图用 `AttnDrag2Rect/smoke_sd15/` 的 `in_001.png`、`mask_001.png`、`in_002.png`、`mask_002.png`。`001` 为 512×416，`002` 为 512×344。

整条路线只使用输入 mask `M_content` 和中间 mask `M_pw`。

## 第 0 步：目录与设计（已完成）

交付：本目录中的 `README.md`、`design.md`、`plan.md`。

## 第 1 步：由 `M_content` 画出 `M_pw`

本机 CPU 即可。新增：

```text
piecewise/boundary.py
scripts/preview_boundary.py
```

`preview_boundary.py` 读入一张图和一张输入 mask，写出：

- `runs/boundary/<name>_segments.json`
- `runs/boundary/<name>_overlay.png`：源边界、目标轴线、台阶
- `runs/boundary/<name>_mpw.png`

`τ` 按 `design.md` 的规则由这张图自己计算，默认 `α = 0.04`。同一脚本再跑 `α = 0.02` 和 `α = 0.06`。每张图记下实际像素 `τ`、`g_p90` 和 `τ_cap`。

验收：

- `001`：典型窄缝收到画布边，实际 `τ` 接近这张图自己的缝宽。
- `002`：左边保持贴 `x = 0`；右边底部窄缝收到画布边，顶部宽楔留在 `M_pw` 外面。
- `α = 0.06` 时 `002` 会有更多右边界被收进去，只作上限放宽的对照。
- 同一张图改分辨率后，相对行为保持稳定。
- `M_pw` 的边界只含水平和竖直走向。

这一步不生成点对，也不加载模型。

## 第 2 步：用现在的方法，target 换成 `M_pw`

新增 `scripts/preview_pairs.py`。handle 仍按现在的方式从 `M_content` 得到，调用 `preview_out_image_m(image, [handle, M_pw])`，画出点对。

验收：

- 所有 target 都在 `M_pw` 内。
- `002` 顶部宽楔的画布最右列没有 target。
- 点对数量和位移可以和现在 target 为全图矩形的结果对照。

邻域匹配若要做，放在这一步的可选开关里，不替换主路径。

## 第 3 步：像素域 copy 预览，并置空

用第 2 步的点对做一次像素拷贝，得到预览图，再乘 `M_pw`，外面置 0。同时保留现在全图矩形 target 的预览作对照。

新增 `scripts/preview_warp.py`。

验收：

- 预览有效区外形与 `M_pw` 一致。
- `M_pw` 外面全是 0。
- `002` 顶部右侧仍留着空区；全图矩形对照里同一区域被拉到画布边。

## 第 4 步：Z-Image 上做一步 copy-paste 拖点

从这一步开始用 Atlas。复用 `ZImageBackend` 和 `run_drag`。点对来自第 2 步。解码得到 `I_drag`，再写 `I_pw = I_drag * M_pw`。

每张图写入 `runs/<name>/`：`i_drag.png`、`i_pw.png`、`m_pw.png`、`pairs.json`、`meta.json`。

协议先固定为：长边 512、12 步、`start_t = 0.4`、`end_t = 0.3`、`noise_scale = 0.6`、seed 42、prompt `"A photo of a scene."`、CFG 1、无梯度。权重用 Z-Image 基座，不用 Turbo。

验收：

- `001`、`002` 都能跑完。
- `i_pw.png` 在 `M_pw` 外面为 0。
- `i_drag.png` 单独保存，便于看置空前模型填了什么。
- `M_pw` 边界仍为正交。

## 第 5 步：打开内容约束

同一协议打开 Frontier 已有的内容约束。mask 仍用 `M_content`。输出仍走 `I_drag` → `I_pw`。

验收：反向传播走通；`M_pw` 内边界形状与第 3 步预览一致；`I_pw` 在 `M_pw` 外面仍为 0。

## 第 6 步：同一套 Z-Image 做 inpainting

第一版阶段二不换模型。读取第 5 步的 `i_pw.png` 和 `m_pw.png`，令 `M_inpaint = 1 - M_pw`，写出 `m_inpaint.png`。

用同一套 Z-Image 基座权重走 inpaint：`image=I_pw`，`mask_image=M_inpaint`，`strength=1.0`。得到 `I_inpainted` 后合成：

```text
I_out = I_inpainted * M_inpaint + I_pw * M_pw
```

写出 `i_inpainted.png` 和 `i_out.png`。

对照三张图：现在的整图矩形化拖点、只做阶段一的 `I_pw`、阶段二之后的 `I_out`。

验收：`I_out` 为完整矩形；`M_pw` 内与 `I_pw` 一致；`002` 顶部右侧的补全接到保留下来的内容上。

若 `002` 的宽洞接缝或结构明显不够，再开第 6b 步：阶段一的 `I_pw` 不动，只把阶段二换成另一套补全模型。两套模型之间只传 `I_pw` 和 `M_inpaint`。第 6b 步不进入第一版主路径。

## 第 7 步：接到 Klein

Z-Image 的第 4 到第 6 步通过后，再考虑 Klein。Klein 先只做阶段一拖点，stride 16 要单独记录投影后还剩多少点对。Klein 的阶段二到那时再决定是自己做 mask 写回，还是把 `I_pw` 交给 Z-Image 补全。

## 第 8 步：再往后才做的事

- 邻域匹配或调和场替换几何点对。
- 论文式的短台阶合并。
- LongCat、MOSS、SANA。
- 正式测试集。

## 当前下一步

下一步执行第 1 步：在本机由 `M_content` 画出 `M_pw`，先看 `001`、`002` 的 overlay。
