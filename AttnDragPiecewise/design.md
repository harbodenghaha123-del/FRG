# 设计理解：阈值分段矩形化

日期：2026-12-21。本文按现有一步 copy-paste 管线来写。施工顺序以 [plan.md](plan.md) 为准。

## 1. 现有方法实际在做什么

`AttnDrag2Rect` 和 `AttnDragFrontier` 的矩形化是一步操作，不是论文里的网格迭代。

`region_fill_attn.py` 和 `attnflow/geometry.py` 从输入 mask 得到两块区域：

- handle：内容 mask 去掉一圈边。
- target：整张画布，全 1。

`preview_out_image_m` 把 handle 按行列缩放到 target，得到 source / target 点对。随后 `copy_and_paste` 在回程的若干步里，把 source 格子拷到 target 格子，解码出图。Frontier 的 `loop.py` 也是这一次拷贝。

`drag.py` 的 `postprocess` 里有合成：

```text
image = generated * mask + original * (1 - mask)
```

矩形化入口把这件事关掉了。`auto_sequencedrag_redoing_withattn.py` 里对应代码是注释掉的，因为当时 target 已经是全图，mask 在那条路径上被当成全 1。解码结果整图保留，空洞由模型在去噪里自己填。

本路线保持这一步 copy-paste。改动是：target 从全图画布换成 `M_pw`；没有被这次拖点生成的位置保持为空，留给后面的 inpainting。

## 2. 两张 mask

整条路线只使用两张 mask。

- `M_content`：输入内容 mask。`mask >= 250` 为有效内容。与现在相同。
- `M_pw`：中间的 piecewise rectangular boundaries mask。内部为 1，边界只含水平段、竖直段和正交台阶。

点对仍由现在的 handle / target 生成。handle 继续来自 `M_content`，target 改为 `M_pw`。不必再拆 warp mask、keep mask、inpaint mask。`M_pw` 外面的 0 就是阶段一之后仍为空、要交给 inpainting 的区域。

## 3. 从 `M_content` 画出 `M_pw`

对 `M_content` 逐行、逐列扫描四边：`x_left(y)`、`x_right(y)`、`y_top(x)`、`y_bottom(x)`。

阈值 `τ` 决定一段边能否收到一条轴线。以左边为例，候选轴线先取画布边 `x = 0`：

- 段内起伏和相邻跳变都不超过 `τ` 时，这一段收到该轴线。用户例子里 `(0,0)-(4,100)` 收到 `(0,0)~(0,100)`，属于这一类。
- 超出 `τ` 时切开。下一段只在自己附近拉直。用户例子里 `(4,101)~(120,108)` 收到自己附近的轴线，属于这一类。
- 两段轴线不同时，用正交台阶连接。

右边、上边、下边同样处理。`M_pw` 由这些目标轴线和台阶围成。

`τ` 不取全局固定像素值。它同时跟分辨率和这张图自己的缝宽有关。

Flickr `mask_erode` 共 110 张，原图短边中位数约 779。每张图四边缝宽的 p90，再取最大的一边：最小 7，中位 28，p90 为 80，最大 674。相对短边的中位比例约 0.041。`001` 原图右侧缝宽 p50/p90 是 8/10；`002` 是 42/80。同一套像素阈值不可能同时适合这两张图。

分辨率一变，像素缝宽也跟着变。`002` 收到 500×300 后，右侧 p50/p90 变成 14/27；收到 300×500 后变成 23/44。此时若取 `τ = 20`，大约 43% 的右边界行能收到画布边；`τ = 32` 时升到 66%。`001` 在同样尺寸下，`τ = 8/20/32` 都能盖住约 98% 的右边界行。所以对 300×500 手写 20 或 32，只是某一张图上的试探值，不能当方法参数。

第一版用一条固定规则，让每张图自己算出 `τ`：

```text
short = min(H, W)
τ_cap = round(α * short)
τ = min(g_p90, τ_cap)
```

`g_p90` 是四边缝宽 p90 的最大值。缝宽统计时丢掉空行、空列，以及大于 `0.25 * short` 的缺口，这些通常是缺角，不是可拖的窄缝。`α` 是整次实验共用的相对上限，默认 `0.04`，对照跑 `0.02` 和 `0.06`。日志里记下这张图实际用的像素 `τ`。

这样，`001` 这类窄缝图会取到自己的缝宽，边收到画布；`002` 这类宽楔图会被 `τ_cap` 卡住，只收窄的那一段，宽的一段留在 `M_pw` 外面。

## 4. 对应关系

主路径沿用现在的方法：`preview_out_image_m(image, [handle, M_pw])`。target 像素按行列反查到 handle 里的 source。因为 `M_pw` 比全图画布小，宽洞不再进入这次拖点，搜索范围自然落在各段附近。

邻域匹配是可选修正。几何 source 给出之后，只在附近 `50×50` 的 content 里做 patch 匹配，用来把点吸附到窗框、屋顶线这类结构上。`sequence_match.py` 的全图搜索不进入主路径。调和位移场同样只作对照。

## 5. 两阶段的输入输出

两阶段之间只交接像素图和 `M_pw`。阶段一的 latent 不直接送给阶段二。原因是：空洞要在像素上置 0；VAE 会把洞边和已知区混在同一格子里；后面若换补全模型，VAE 也可能不同。

整条链路的张量如下。图像都是 RGB，`uint8`，形状 `H×W×3`。mask 都是单通道，取值 `{0,1}`，形状 `H×W`。

| 名字 | 产生步骤 | 含义 |
| --- | --- | --- |
| `I_in` | 输入 | 拼接图，洞为黑 |
| `M_content` | 输入 | 有效内容为 1 |
| `M_pw` | 几何 | piecewise 目标区为 1 |
| `source`, `target` | 几何 | 像素点对，target 落在 `M_pw` 内 |
| `I_drag` | 阶段一解码 | 拖点后的整图，洞外可能已被模型填上 |
| `I_pw` | 阶段一置空 | `I_drag * M_pw`，`M_pw == 0` 处为 0 |
| `M_inpaint` | 阶段二准备 | `1 - M_pw`。Z-Image inpaint 约定：1 表示要补，0 表示保留 |
| `I_inpainted` | 阶段二 | 补全模型输出的完整矩形图 |
| `I_out` | 合成 | 最终结果 |

目录约定，一张图一个子目录 `runs/<name>/`：

```text
input.png
m_content.png
m_pw.png
pairs.json
i_drag.png
i_pw.png
m_inpaint.png
i_inpainted.png
i_out.png
meta.json
```

`meta.json` 记录 `τ`、`α`、模型名、步数、seed、prompt。阶段二只读 `i_pw.png` 和 `m_pw.png`，据此生成 `m_inpaint.png`。

### 5.1 阶段一怎么跑

输入：`I_in`、`M_content`、`M_pw`、点对、prompt。

过程与现在相同：编码 `I_in`，反演，回程 copy-paste，可选内容约束，解码得到 `I_drag`。内容约束仍用 `M_content`。

然后置空：

```text
I_pw = I_drag * M_pw
```

`I_drag` 要留下来，用来检查模型在置空前填了什么。交给阶段二的是 `I_pw`。

阶段一输出检查：

- `I_pw` 在 `M_pw == 0` 处全为 0。
- `M_pw` 的外轮廓是水平和竖直段。
- `I_pw` 在 `M_pw == 1` 处有内容，没有大块新黑洞。

### 5.2 阶段二怎么跑

输入：`I_pw`、`M_inpaint = 1 - M_pw`、prompt。

`I_pw` 洞外已经是 0，这与 `ZImageInpaintPipeline` 的准备一致：该 pipeline 会做 `masked_image = init_image * (mask < 0.5)`，再编码已知区。

过程：按 mask 补全，得到 `I_inpainted`。每个去噪步把已知区写回：

```text
latent = (1 - M_inpaint) * known_latent_at_this_noise + M_inpaint * denoised_latent
```

这是 Diffusers `ZImageInpaintPipeline` 里的写法。`mask=1` 用模型更新，`mask=0` 用加噪后的原图 latent。

然后合成：

```text
I_out = I_inpainted * M_inpaint + I_pw * M_pw
```

也就是 `x_inpainted * mask + x_原来 * content`。这里的“原来”是 `I_pw`，不是输入图 `I_in`。`I_pw` 里已经是收到正交边界后的内容。

阶段二输出检查：

- `I_out` 是完整矩形，没有剩余黑洞。
- `M_pw == 1` 处与 `I_pw` 一致。
- 补全内容和 `M_pw` 边界相接。

## 6. 一套模型还是两套模型

第一版用一套模型串起来：阶段一和阶段二都用已经跑通的 **Z-Image 基座权重**，不用 Turbo。Frontier 计划里写过，Turbo 不做反演；阶段一必须用基座。阶段二为了对照干净，也加载同一套基座，只是换成 inpaint 调用方式。

一套模型的做法：

1. 用现有 `ZImageBackend` 跑阶段一，写出 `I_pw`。
2. 释放拖点占用的 transformer，或等阶段一进程结束。
3. 用同一目录里的 VAE、文本编码器和 transformer 构建 inpaint 流程。Diffusers 已有 `ZImageInpaintPipeline`，组件与 `ZImagePipeline` 相同。
4. 调用时传入 `image=I_pw`、`mask_image=M_inpaint`、`strength=1.0`。未知区从最大噪声走完整补全。
5. 合成得到 `I_out`。

这样串的原因：

- 阶段一已经在这套权重上跑通反演和 copy-paste。
- 同一 VAE，`I_pw` 的编码约定不会在两阶段之间改掉。
- 4090 上两阶段按顺序跑，不必同时驻留两套大模型。
- 先看几何改动本身，不把“换了补全模型”混进第一张主表。

一套模型也有限制。Z-Image 基座是生成模型，inpaint pipeline 是用 mask 把已知区写回，不是单独训练的 fill 权重。`001` 这种窄缝，阶段一之后 `M_inpaint` 很小，一套模型通常够用。`002` 顶部宽楔、以及数据集里更大的缺角，洞更大，同一套基座补出来的结构和接缝可能不够稳。

所以保留两套模型作为第二条方案，不作为第一版主路径：

- 阶段一仍用 Z-Image 基座做拖点，输出仍是 `I_pw`。
- 阶段二换成更擅长补洞的模型。输入输出接口不变，仍是 `I_pw` + `M_inpaint` → `I_inpainted` → `I_out`。
- 两套模型之间只传像素。即使碰巧都是 RGB，也不传 latent。

什么时候启用两套模型：同一套 Z-Image 在 `002` 这类宽洞上，接缝或结构明显差于“只换阶段二模型”的对照。到那时只替换阶段二，阶段一的点对和 `I_pw` 不动。Atlas 上目前为这条线准备的是 Z-Image 与 Klein 基座，专用 fill 权重另下，不在第一版里假设已经存在。

Klein 第一版先不承担 inpaint。它的拖点网格是打包后的 stride 16，当前也没有接好的 Klein inpaint 入口。Z-Image 两阶段走通后，再决定 Klein 是自己做 mask 写回，还是阶段二继续交给 Z-Image。

## 7. 和论文的差别

论文在网格上迭代优化拼接和 piecewise 边界，再 warp、blending。本路线的输入已经是拼好的图。边界目标来自论文的 piecewise rectangular 形状；实现走现有的一步 copy-paste，然后把未生成区域置空，再 inpainting。

## 8. 第一版固定下来的选择

- 新代码放在 `AttnDragPiecewise`，拖点复用 `AttnDragFrontier`。
- 只维护 `M_content` 和 `M_pw`。阶段二的 `M_inpaint` 由 `1 - M_pw` 当场得到。
- `τ` 按每张图计算：`τ = min(g_p90, round(0.04 * min(H, W)))`。
- 点对主路径用现在的 `preview_out_image_m`，target 换成 `M_pw`。
- 阶段一输出 `I_drag`，置空后得到 `I_pw`。
- 阶段二第一版与阶段一同一套 Z-Image 基座，按 `M_inpaint` 补全，再合成 `I_out`。
- 两套模型只作为阶段二的替换对照，接口仍是 `I_pw` 和 `M_inpaint`。
- 开发图先用 `001`、`002`。本机做 mask 和点对，GPU 步骤在 Atlas 上跑。
- prompt 两阶段先都用 `"A photo of a scene."`。CFG 阶段一保持 1；阶段二先单独记录所用 guidance，不和阶段一绑成同一个数。
