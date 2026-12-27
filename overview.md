# FRG 项目总览

这份文档给合作者和写作者看。它说明三个目录各自在做什么、方法流程长什么样、彼此有什么共同点和差别，以及现在做到哪一步。协作同步规则见 [rules.md](rules.md)。

三个目录是同一条研究线上的三个阶段，不是三个无关项目。

| 目录 | 阶段 | 现在有什么 |
| --- | --- | --- |
| `AttnDrag2Rect/` | 第一代完整代码 | SD1.5 上的整图矩形化拖点 |
| `AttnDragFrontier/` | 第二代完整代码 | 同一套整图矩形化，换到 Z-Image、FLUX.2 Klein |
| `AttnDragPiecewise/` | 第三代，仍在设计阶段 | 先收到 piecewise 正交边界，再 inpainting |

写论文或对外介绍时，先分清这三层：任务相同，几何目标和基座模型不同。

## 1. 共同任务

输入是一张已经拼好的图，以及一张内容 mask。

- 图像：有效内容周围有不规则黑洞，常见于多图拼接后的全景。
- mask：`mask >= 250` 的位置是有效内容，其余是空洞。

目标是得到一张能放进普通矩形窗口的完整图，同时尽量保住原来的内容，少拉歪直线和物体。

直接裁剪会丢掉边缘内容。直接对黑洞做 inpainting，洞的边界是斜的、碎的，补出来的结构和接缝不稳定。这三条路线都先用几何把内容搬到更规则的边界上，再让扩散模型补剩下的空洞。

共同骨架是：

```text
拼接图 + 内容 mask
    -> 由 mask 生成 source / target 点对
    -> 编码到潜空间
    -> 反演到中间噪声
    -> 回程中把 source 格子 copy-paste 到 target 格子
    -> 可选：用注意力或特征做内容约束
    -> 解码出图
```

点对不是手点的。`preview_out_image_m` 把 handle 区域按行列缩放到 target 区域，得到每个 target 像素对应的 source 位置。随后只保留边界附近、或 target 落在空洞里的点。拖点发生在 VAE 潜空间格子上，不是在 RGB 像素上直接涂抹。

## 2. 三条路线的共同点和区别

共同点：

- 输入都是拼接图加内容 mask。
- 点对都来自 mask 的几何缩放，不靠人工点选。
- 编辑动作都是潜空间 copy-paste，一次拖完，不是论文里那种网格迭代优化。
- 都希望内容区少被模型重画。

区别：

| 项目 | 几何目标 | 基座 | 空洞怎么补 | 代码状态 |
| --- | --- | --- | --- | --- |
| AttnDrag2Rect | 整张画布矩形 | SD1.5 UNet | 拖点去噪过程中由模型自己填 | 完整可跑 |
| AttnDragFrontier | 整张画布矩形 | Z-Image、FLUX.2 Klein 等 flow 模型 | 同样由拖点去噪自己填 | 两套基座已跑通，新基座未接拖点 |
| AttnDragPiecewise | 阈值决定的 piecewise 正交边界 | 第一版继续用 Z-Image | 阶段一先置空，阶段二再按 mask inpaint | 只有设计文档，还没有实现代码 |

前两代的差别主要在基座和采样器。第三代的差别在几何目标：宽洞不再强行拉到画布边，而是留成正交台阶，交给后面的补全。

参考论文 *Content-Preserving Image Stitching With Piecewise Rectangular Boundary Constraints* 用网格能量迭代优化 piecewise 边界。本仓库前两代没有走那条优化；第三代借用它的边界形状，实现仍打算沿用现有的一步 copy-paste。

## 3. AttnDrag2Rect：SD1.5 整图矩形化

这是第一代完整实现。入口是 `region_fill_attn.py` 的 `auto_match_fill`。

### 3.1 流程

```text
读入图像和 mask
    -> mask >= 250 视为内容
    -> handle = 内容区去掉一圈边
    -> target = 整张画布，全 1
    -> preview_out_image_m(image, [handle, target]) 得到点对
    -> 点坐标除以 8，对齐 SD1.5 潜空间
    -> auto_drag:
         编码
         DDIM/SDE 反演到 start_t
         回程在 end_t 之前 copy_and_paste
         同一步用 consistency_keep 做注意力约束
         解码
    -> 写出矩形结果图
```

`region_fill_attn.py` 里的关键调用是：

```python
handle_region, target_region = get_redistribution_ht_region_mask(mask_path)
preview_image, src_points, trg_points = pre_util.preview_out_image_m(
    image=original_image.copy(),
    selected_masks=[handle_region, target_region],
)
source = src_points // 8
target = trg_points // 8
result_image = adsria.auto_drag(
    drag_data=drag_data, steps=40, start_t=0.4, end_t=0.3,
    noise_scale=0.6, seed=42, source=source, target=target,
)
```

`auto_drag` 回程里真正搬内容的是这一句：

```python
latent = copy_and_paste(hook_latent, latent, source_seq, target_seq) if t_last_t >= end_t else latent
```

默认实验设置：40 步，`start_t=0.4`，`end_t=0.3`，`noise_scale=0.6`，prompt `"A photo of a scene."`，`consistency_keep` 权重 300。

`drag.py` 的后处理里本来有合成：

```text
image = generated * mask + original * (1 - mask)
```

矩形化入口把这步关掉了。因为 target 已经是全图，解码结果整图保留，空洞交给模型在去噪里填。

### 3.2 代码地图

| 文件 | 作用 |
| --- | --- |
| `region_fill_attn.py` | Flickr 矩形化入口 |
| `drag_utils/preprocessing_utils.py` | mask 到点对 |
| `drag_utils/auto_sequencedrag_redoing_withattn.py` | SD1.5 反演、拖点、注意力约束 |
| `drag_utils/cycle_sde.py` | 采样器 |
| `drag_utils/attntools/guidance_functions.py` | `consistency_keep` |
| `drag_utils/sequence_match.py` | 潜空间补丁匹配，矩形化主路径不用它 |
| `smoke_sd15/` | 本地保留的 `001`、`002` 冒烟图和统计 |

仓库里还有 `optim_utils/`、`cri_drag_utils/` 和一批旧 shell。它们是更早的补洞、匹配和实验脚本，不是当前矩形化主入口。

### 3.3 进度

SD1.5 矩形化主路径已经能跑。本地 `smoke_sd15/stats.json` 记录过长边 512 的 `001`、`002`：点对能生成，40 步能跑完。`002` 的空洞相对输入变化很大，说明模型确实改了洞区，但这不是修复质量分数。

这一代的限制也清楚：target 永远是整张画布。窄缝可以拉过去；像 `002` 右侧那种上宽下窄的黑洞，会被整段拉到画布边，内容容易被拉长。

## 4. AttnDragFrontier：同一几何，换前沿基座

这是第二代完整实现。几何仍是整图矩形化，采样器从 SD1.5 的 UNet/DDIM 换成 flow 模型。施工说明见 `AttnDragFrontier/plan.md`。

### 4.1 流程

```text
读入图像和 mask，长边缩到 512，边长对齐到 16
    -> content_regions: handle 来自内容，target 仍是全 1
    -> preview_out_image_m 得到像素点对
    -> backend.encode
    -> 按 flow Euler 从干净 latent 反演到 start_t
    -> 回程:
         sigma >= end_t 时 copy_and_paste
         可选 consistency_keep 或内容区特征约束
         Euler 走一步
    -> backend.decode
```

入口是 `attnflow/tasks/rectangle.py`。它调用：

```python
content, source, target = pixel_point_pairs(image, mask)
result_rgb = run_drag(
    backend, rgb, source, target, args.prompt,
    steps=args.steps, start_t=args.start_t, end_t=args.end_t,
    noise_scale=args.noise_scale, seed=args.seed,
    guidance=args.guidance, g_weight=args.g_weight,
    content_mask=content,
)
```

`run_drag` 的骨架在 `attnflow/loop.py`：

```python
latent = backend.encode(image_rgb)
# 反演，保存 trajectory
latent = blur_source(trajectory[-1], source_px, backend.latent_stride, noise_scale)
for index in range(steps, 0, -1):
    if sigma >= end_t:
        latent = copy_and_paste(trajectory[index], latent, source_px, target_px, backend.latent_stride)
    velocity = backend.velocity(latent, sigma)  # 可换成带约束的速度
    latent = latent + (sigmas[index - 1] - sigmas[index]) * velocity
return backend.decode(latent)
```

点坐标按各模型自己的 `latent_stride` 投影，不再写死除以 8。Z-Image 的拖点打在 16 通道、stride 8 的 VAE 格子上。Klein 打包后是 128 通道，当前拖点 stride 为 16。

默认实验设置：12 步，`start_t=0.4`，`end_t=0.3`，`noise_scale=0.6`，CFG 1，prompt 仍是 `"A photo of a scene."`。

### 4.2 代码地图

| 文件 | 作用 |
| --- | --- |
| `attnflow/tasks/rectangle.py` | 矩形化命令行入口 |
| `attnflow/geometry.py` | 缩放图像，调用旧的点对函数 |
| `attnflow/loop.py` | 反演、copy-paste、可选梯度 |
| `attnflow/latent.py` | 格子投影和拷贝 |
| `attnflow/backends/zimage.py` | Z-Image 后端 |
| `attnflow/backends/flux2klein.py` | FLUX.2 Klein 后端 |
| `attnflow/objectives.py` | `consistency_keep` 和内容区特征损失 |
| `drag_utils/preprocessing_utils.py` | 与第一代相同的点对几何 |
| `plan.md` | 迁移施工图和已跑通记录 |
| `plan_backbone_ablation.md` | LongCat、MOSS、SANA 的消融计划 |

`region_fill_attn.py` 仍是 SD1.5 旧入口，不能拿来跑新模型。

### 4.3 进度

已完成：

- Z-Image、Klein 的 VAE 往返。
- 两套模型在 Flickr `002` 上的无梯度拖点。
- 注意力/内容约束的反向传播接通。

2026-12-18 的记录：Z-Image 带梯度时内容区 MAE 约 3.61，Klein 约 4.44。`consistency_keep` 的 loss 在 1e-4 左右，梯度能反传，但对画面的推动还很小。后续消融表明，把 `g_weight` 加到很大，或改成内容区空间 L1，内容区 MAE 也几乎不动。空洞 MAE 只说明洞区像素变了，不能当成修复质量。

未完成：

- LongCat、MOSS、SANA 的权重已下载，CPU 上做过 codec 重建；GPU 反演、拖点和梯度还没验证。
- 正式测试集、配对统计和盲评还没开始。
- 几何仍是整图矩形，宽洞问题没有在这一代解决。

## 5. AttnDragPiecewise：分段矩形化，目前只有设计

这是第三代。目录里现在只有 `README.md`、`design.md`、`plan.md`，没有实现代码。下面写的是已经定下来的设计方案，不是已经跑通的程序。

### 5.1 为什么要改几何

前两代把内容一次性拉到画布外接矩形。`001` 的典型缝宽只有几个像素，这样做问题不大。`002` 右侧黑洞从顶部约几十像素收到底部几个像素，整图矩形化会把宽的那一端拉得很长。

第三代改成：窄缝仍收到画布边；宽洞留成水平/竖直台阶，先得到 piecewise 正交边界，再单独 inpaint。

### 5.2 设计中的流程

```text
I_in + M_content
    -> 扫描四边，按这张图自己的阈值 τ 切段
    -> 画出 M_pw：内部为 1，边界只有水平和竖直段
    -> handle 仍来自 M_content，target 改成 M_pw
    -> 仍用 preview_out_image_m 生成点对
    -> 阶段一：现有 copy-paste 拖点，得到 I_drag
    -> I_pw = I_drag * M_pw，M_pw 外面置 0
    -> 阶段二：M_inpaint = 1 - M_pw，对 I_pw 做 diffusion inpainting
    -> I_out = I_inpainted * M_inpaint + I_pw * M_pw
```

两阶段之间只交接像素图和 `M_pw`，不交接阶段一的 latent。

阈值不手写固定像素。每张图自己算：

```text
τ = min(g_p90, round(0.04 * min(H, W)))
```

`g_p90` 是四边缝宽 p90 的最大值。`001` 这类窄缝图会取到自己的缝宽；`002` 这类宽楔图会被相对上限卡住，只收窄的一段。

第一版两阶段都用同一套 Z-Image 基座。阶段一继续走 Frontier 已跑通的拖点；阶段二改走 inpaint，每个去噪步把已知区写回。只有宽洞补全明显不够时，才考虑把阶段二换成另一套补全模型。

### 5.3 进度

已完成：设计文档和实施计划。

未开始：

- 由 mask 画出 `M_pw`
- 点对、像素域预览
- Z-Image 阶段一拖点
- 阶段二 inpainting
- Klein 及其他基座

计划中的下一步是本机 CPU 上先画出 `001`、`002` 的 `M_pw`，确认边界形状后再上 GPU。

## 6. 写作者需要抓住的对比

如果只记一件事：三代都在做“拼接图矩形化”，差别是目标边界和生成模型。

1. **AttnDrag2Rect** 证明了：用 mask 自动生成点对，再在 SD1.5 潜空间 copy-paste，可以把不规则拼接图收成矩形。
2. **AttnDragFrontier** 把同一套几何搬到 Z-Image 和 Klein。拖点能跑通，但内容约束目前推不动画面，宽洞仍靠整图拉伸。
3. **AttnDragPiecewise** 准备改目标边界。窄缝继续拖，宽洞留给 inpainting。这一代还没有代码结果，不能写成已经完成的实验。

写方法时不要把第三代的设计数字写成已测结果。写进度时也不要把 Frontier 的空洞 MAE 写成修复质量。

## 7. 建议阅读顺序

1. 本文，先建立三条路线的关系。
2. `AttnDrag2Rect/region_fill_attn.py`，看第一代入口。
3. `AttnDragFrontier/plan.md` 和 `attnflow/loop.py`，看第二代怎么换基座。
4. `AttnDragPiecewise/design.md`，看第三代准备怎么改几何。
5. `rules.md`，看代码如何在本地、服务器和 GitHub 之间同步。
