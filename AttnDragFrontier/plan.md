# AttnDrag 迁到前沿 VAE 模型

日期：2026-12-17。方法骨架保持现在的矩形化拖点，不去掉注意力外观约束。本文件是后续写代码的施工图。

2026-12-20 追加：[基座模型消融计划](plan_backbone_ablation.md)涵盖 LongCat、MOSS 和 SANA 的权重来源、适配接口和配对实验。下文提到的 `mae_hole` 是相对缺损输入的变化量，不是修复质量。

## 权重放在哪

第一批选了两套带 VAE、能在 Atlas 的 RTX 4090（24GB）上以 bf16 运行的公开权重。hf-mirror 的大文件会 302 到 `cas-bridge.xethub.hf.co`，实验室访问那个地址握手失败，所以改从 ModelScope 拉。

目录：`/sharefiles4/denghaobo/models/AttnDragFrontier/`

| 本地目录 | 仓库 | 为什么是它 |
| --- | --- | --- |
| `Z-Image/` | `Tongyi-MAI/Z-Image` | Apache 2.0。2026-01-27 的基础模型，约 50 步，带 CFG。单流 DiT，FLUX.1 VAE。这是第一套要接上的后端 |
| `FLUX.2-klein-base-4B/` | `black-forest-labs/FLUX.2-klein-base-4B` | Apache 2.0。2026-01 的 FLUX.2 小模型里未做少步蒸馏的那一档，5 个双流块 + 20 个单流块，另一套 VAE。4090 放得下 |

2026-12-18 00:46 下载结束。日志里有 `ALL_DOWNLOADS_DONE`，没有失败记录，也没有残留的 `.part`。Z-Image 19.13 GiB，FLUX.2 Klein base 4B 14.88 GiB，清单里的文件都在。怎么跑见仓库里的 `README.md`。

没有下的：

- `Z-Image-Edit`、`Z-Image-Omni-Base`：官方仓库仍写着未发布。
- `Z-Image-Turbo`：同一骨架，但为 8 步蒸馏且不使用 CFG，不纳入统一的未蒸馏 flow 反演对照。
- `FLUX.2-klein-4B` 蒸馏版：和 base 同结构，少步，同样不纳入该对照。根目录那份 Comfy 单文件也没下，只留 Diffusers 目录。
- Qwen-Image 20B：Apache，但是 bf16 约 40GB，24GB 卡放不下。
- Qwen-Image-2.1、SD3.5、FLUX.2 dev、HunyuanImage 3.0：不是这份计划里的宽松许可，或者放不进 24GB。
- HiDream-O1：没有 VAE，点拷贝没有网格。

`attn2rect` 是 torch 2.0.1+cu117、diffusers 0.27.2，加载不了 `ZImagePipeline` / `Flux2Transformer2DModel`（配置写明 diffusers 0.37）。5090 是 sm_120，这版 PyTorch 也跑不了。新环境先装在 4090 上。CUDA 设备顺序和 `nvidia-smi` 不一致：这次探测里 `CUDA_VISIBLE_DEVICES=0` 才是 4090。选卡时打印 `torch.cuda.get_device_name`，不要按 nvidia-smi 的 0 号去用。

## 从 AttnDrag2Rect 搬过来的代码

新目录：`C:\Users\ASUS\Desktop\FirstResearch\AttnDragFrontier`。图片、输出、`.pyc`、LoRA 和旧脚本没搬。

| 文件 | 角色 |
| --- | --- |
| `drag_utils/preprocessing_utils.py` | 掩码到点对。矩形化的几何在这里，和模型无关。`run_process` 里才懒加载 SD 的 `drag` |
| `drag_utils/attntools/guidance_functions.py` | `consistency_keep`：形状损失 + 外观损失。目标函数留下 |
| `drag_utils/attntools/functions.py`、`ptp_utils.py`、`vis_utils.py` | 注意力存储和特征钩子。存储按 UNet 的 down/mid/up 分桶，新后端要换成「按层」 |
| `drag_utils/sequence_match.py` | 潜空间补丁匹配。零向量判断写死 4 通道，只能当 SD 参考 |
| `drag_utils/cycle_sde.py`、`drag.py`、`auto_sequencedrag_redoing_withattn.py` | SD1.5 的采样器和拖点循环，当骨架的对照实现，不直接套到新模型上 |
| `region_fill_attn.py` | Flickr 矩形化入口。路径还是旧的 AutoDL 路径，只作任务定义 |

SD1.5 冒烟（Flickr `001`、`002`，长边 512，40 步）说明：潜空间拷贝能跑完，但 `cycle_sde.py` 里把 `consistency_keep` 的梯度注释掉了，内容区会被整图重画，空洞会被模型自己补。迁过去时这段梯度要接上，否则换更强的模型也只是换了一种幻觉。

## 骨架不变

一次编辑仍然是这五步，顺序不改：

1. 用掩码在像素坐标上生成 source / target 点对（`preview_out_image_m`）。
2. 编码到 VAE 潜空间。点坐标换成这个潜空间的格子，不是写死 `// 8`。
3. 从干净潜变量反演到 `start_t`（现在是 0.4），记下每一步的状态。
4. 从噪声端走回来。在 `end_t`（现在是 0.3）之前，把 source 格子上的潜变量拷到 target 格子。
5. 同一步里再跑一次「原图分支」和「编辑分支」。用 `consistency_keep` 对编辑分支的噪声/速度做一次梯度修正。特征来自靠后一层的图像 token，不再是 `up_blocks[-1].resnets[-2]`。

CFG 现在被 `scale_schedule(1, 1, ...)` 固定成 1。Z-Image 基础模型支持 CFG，第一版仍用 1，先把反演和拷贝跑对，再单独加引导强度。

## 新代码怎么拆

放在 `AttnDragFrontier/attnflow/`，不要改 `drag_utils` 里的 SD 文件，除非是修导入。

```
attnflow/geometry.py      # 调 preprocessing，输出像素点对
attnflow/latent.py        # 编码、解码、按格子拷贝、按比例加噪
attnflow/objectives.py    # 调 consistency_keep
attnflow/loop.py          # 上面五步。只认识 Backend 接口
attnflow/backends/base.py
attnflow/backends/zimage.py
attnflow/backends/flux2klein.py
attnflow/tasks/rectangle.py   # 从 region_fill_attn.auto_match_fill 拆出的任务
```

`Backend` 只暴露这些方法：

```text
encode(image) -> latent                  # 空间张量 [1, C, h, w]
decode(latent) -> uint8 image
invert_step(latent, t_now, t_next, cond) -> (latent_next, state)
denoise_step(latent, t, state, cond, guidance) -> latent
image_text_attention() -> list of (heads, h, w, text_len)
image_features() -> (heads_or_channels, h, w, dim)
text_token_index(prompt) -> LongTensor
latent_stride -> int                     # 像素 / 潜空间格子
```

`loop.py` 不允许出现 UNet、`alphas_cumprod`、`0.18215`、CLIP 长度 77。这些全部留在后端里。

`latent.py` 的拷贝就是现在的 `copy_and_paste`：同一通道、同一空间格子，source 写到 target。格子用 `像素坐标 // latent_stride`，并裁到 `latent.shape[-2:]` 里面。

## 两个后端的真实配置

配置来自已拉下来的 `config.json`，不是论文里的约数。

### Z-Image

- 管道类：`ZImagePipeline`
- 文本：`Qwen3ForCausalLM`，36 层，hidden 2560，词表 151936。条件维 `cap_feat_dim=2560`。词索引用这个分词器，不用 `49405`
- 调度：`FlowMatchEulerDiscreteScheduler`，`num_train_timesteps=1000`，`shift=6.0`，`use_dynamic_shifting=false`
- VAE：`AutoencoderKL`，16 通道，`scaling_factor=0.3611`，`shift_factor=0.1159`。四次下采样，空间是 8 倍。编码是 `(sample - 0.1159) * 0.3611`，解码反过来。不要乘 `0.18215`
- Transformer：`ZImageTransformer2DModel`，`in_channels=16`，30 层，30 头，宽度 3840，`all_patch_size=[2]`，另有 2 层 refiner
- 拖点打在 VAE 的 16×H/8×W/8 上，`latent_stride=8`。2×2 patch 是进 DiT 之后的事，拷贝发生在 patch 之前
- 注意力：30 层都是单流。序列里分清图像 token 和文本 token，切出图像 query 对文本 key 的那一块，再 reshape 成 `(heads, h/16, w/16, text_len)` 交给 `consistency_keep`。特征用倒数第二或最后一层的图像 token

反演不要用 `alphas_cumprod`。沿 flow 的时间从 0 积到 `start_t`，存每步的速度或潜变量；回来时用同一个调度器的 Euler 步。`start_t=0.4`、`end_t=0.3` 先照旧，时间是 flow 的 0–1，不是 DDPM 的 0–999。

### FLUX.2 Klein base 4B

- VAE：`AutoencoderKLFlux2`，`latent_channels=32`，`patch_size=[2, 2]`。配置里没有 Z-Image 那种 `scaling_factor`。编码解码走这个类自己的 `encode` / `decode`，不要套 FLUX.1 的 0.3611
- Transformer：`Flux2Transformer2DModel`，`in_channels=128`，`patch_size=1`，`num_layers=5`（双流），`num_single_layers=20`，24 头，head 128，`joint_attention_dim=7680`，`guidance_embeds=false`
- 32 通道再按 2×2 叠进通道，就是 DiT 看到的 128 通道，空间变为约 H/16。拖点打在 VAE `encode` 返回的那张空间图上，stride 用它的高宽和原图高宽相除得到，不要猜
- 注意力分两段实现。前 5 个双流块：图像流和文本流只在注意力处相加，直接取图像 query × 文本 key。后 20 个单流块：和 Z-Image 一样按 token 类型切片。两段都变成 `(heads, h, w, text_len)`，`consistency_keep` 不用改公式
- 文本长度不是 77。`joint_attention_dim=7680` 是条件通道，不是 token 数

Klein 的适配放在 Z-Image 跑通之后。单流切片可以共用，VAE 和双流块单独写。

## 已跑通（2026-12-18）

环境 `attnflow`：torch 2.6.0+cu124，diffusers 0.43.0，transformers 5.27.1。脚本按显卡名选中 RTX 4090。

VAE 重建，512 渐变图：Z-Image 潜变量 `1×16×64×64`，MAE 0.014；Klein 打包后 `1×128×32×32`，MAE 0.031。

Z-Image 拖点（无梯度），Flickr `002.png` 缩到 512×336，12 步，`start_t=0.4`，`end_t=0.3`：反演和去噪都走完，结果在 `runs/zimage_002.png`。内容区 MAE 3.6，空洞 MAE 98.9。

同一设置打开 `consistency_keep`（`g_weight=150`，每步一次）：反向传播走通，loss 约 1e-4，梯度范数约 0.002–0.006，没有被截断。内容区 MAE 3.61，空洞 MAE 98.9，和没有梯度时几乎一样。损失已经连到潜变量上，但这个权重还推不动画面。结果在 `runs/zimage_002_guided.png`。

Klein base 4B 用同一套 `loop.py`，拖点在打包后的 128 通道网格上（stride 16），同样打开梯度。内容区 MAE 4.44，空洞 MAE 117.8。人物和幻灯片保留，右侧黑楔被屏幕边缘填上，填充处文字发糊。结果在 `runs/flux2_002_guided.png`。

### 梯度消融（同一张 002，Z-Image，12 步，不截断更新）

原 `consistency_keep` 先把注意力图各自做 min-max 归一化，再取整图平均。空间对不齐时这个平均值仍可以接近 0，所以 loss 停在 1e-4 左右。DragDiffusion 和 DiffEditor 用的是编辑区内的特征距离，并且在同一个噪声水平上对潜变量走多步，而不是把一次梯度加到速度上。

| 设置 | 内容区 MAE | 空洞 MAE |
| --- | --- | --- |
| 无梯度 | 3.61 | 98.9 |
| 原损失，g=150 | 3.61 | 98.9 |
| 原损失，g=10000 | 3.60 | 98.9 |
| 原损失，g=50000 | 6.31 | 98.9 |
| 内容区空间 L1，g=200 | 3.62 | 98.9 |
| 内容区空间 L1，g=2000 | 3.60 | 98.9 |
| 内容区空间 L1，g=100000 | 3.66 | 99.0 |
| 内容区空间 L1，每个噪声水平沿梯度走 2 步、步长 8 | 3.68 | 98.3 |

g=50000 时衣服和右边缘出现色块，内容变差。内容区损失的梯度是连上的，但最终像素改善很小；现有日志没有证明后续去噪抹掉了速度修正。固定噪声下步长为 8 的直接潜变量更新有一次 loss 从 0.0020 升到 0.0027。下一步用更小的更新量，记录每步更新前后的 loss，并将内容区图像特征和原损失分开对照。

## 实施顺序

1. 等 `download.log` 出现 `ALL_DOWNLOADS_DONE`。建新环境 `attnflow`：Python 3.11，torch 2.5+（cu124，能在 4090 上跑），diffusers>=0.37，transformers>=4.51。用一张 512 图只做 VAE 重建，确认 Z-Image 的 shift/scale 和 Klein 的 `AutoencoderKLFlux2` 都能还原。这一步不跑 DiT。
2. 写 `Backend` 和 `latent.py`。Z-Image 只做编码、flow 反演、`copy_and_paste`、解码。用 Flickr `002.png` 的 `mask_erode`（上次空洞在右侧）。先不要梯度。看空洞是否被填上、内容区是否比 SD1.5 那次的 MAE 18 更稳。
3. 打开注意力梯度。单流切片接上 `consistency_keep`，`max_guidance_iter_per_step=1`，`g_weights` 从现在的 300 减半试。验收是内容区 MAE 下降，空洞不再长出和场景无关的结构。SD1.5 冒烟里 002 的空洞 MAE 是 102，当作坏对照。
4. 把同一套 `loop.py` 接上 Klein base 4B。只换后端。几何和损失文件不动。
5. 环境能用 5090 之后，再考虑 Qwen-Image 20B。它是全双流，切片方式和 Klein 的前 5 层相同。

## 不要做的事

- 不要在 `attn2rect` 里 `from_pretrained` 这两个模型。
- 不要把权重再拷到 Windows 本机。
- 不要用 Turbo 或少步 Klein 做反演。
- 不要把点拷进 RoPE 之后的 token 序列。拷贝只发生在 VAE 的空间图上。
