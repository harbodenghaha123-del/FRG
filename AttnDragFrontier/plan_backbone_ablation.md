# AttnDrag 矩形化：基座模型消融计划

调研日期：2026-12-20。研究问题：固定几何、反演和拖点协议时，拖点和内容约束带来的增益能否跨基座复现？**先比较每个模型内部的增益，再比较不同模型的绝对效果。** 模型间还同时改变训练数据、参数量和文本编码器，不能把分数差直接归因给单流/双流。

## 1. 模型与分组

- **同一 FLUX.1 VAE：Z-Image ↔ [LongCat-Image](https://huggingface.co/meituan-longcat/LongCat-Image)。** 两者均约 6B、16 通道 VAE、原生潜空间 stride 8；VAE 权重逐字节相同（SHA-256 `f5b59a26…`），shift/scale 一致（0.1159 / 0.3611）。Z-Image 是单流；LongCat 是 10 个双流块再接 20 个单流块，DiT 输入为 64 通道/stride 16，文本编码器为 Qwen2.5-VL-7B。选官方最终 T2I 权重，不用中训 `Dev` 或 `Edit-Turbo`。参见 [技术报告](https://arxiv.org/abs/2512.07584)。
- **FLUX.2 VAE 家族：FLUX.2 Klein base 4B ↔ [MOSS-Image-Base](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base)。** MOSS 是 2026 年 10 月公开的 5B 单流 42 层 DiT，文本编码器为 Qwen3.5-9B。两者原生 VAE 都是 32 通道、stride 8；当前 Klein 拖点和 MOSS 的计划实现都用 BN 归一化的 128 通道 packed 网格（stride 16）。MOSS 换了小解码器，**不是同一份 VAE**；先单测重建，再解释编辑差异。不启用模型自带布局 JSON、跳层引导或后处理。参见 [技术报告](https://arxiv.org/abs/2610.23374)。
- **压缩边界：[SANA 1.5 1.6B](https://huggingface.co/Efficient-Large-Model/SANA1.5_1.6B_1024px_diffusers)。** 图像自注意力是线性注意力，图文仍有独立的交叉注意力。DC-AE 是确定性自编码器，不是 KL VAE；32 通道、stride 32、scale 0.41407。共同按 flow velocity 做 Euler 是可检验的迁移路线；官方原生是 flow-DPM-Solver++，另作敏感性实验。它用来测粗网格下细边缘、文字和窄洞何时失效，不混进 FLUX 家族的架构对照。参见 [Diffusers 文档](https://huggingface.co/docs/diffusers/api/pipelines/sana)。

上述三套权重的模型卡标注 Apache-2.0；SANA 的 Gemma 组件另有条款。“公开权重”不等于训练数据或所有组件也按同一许可公开。

候补和排除理由：

- [ERNIE-Image](https://huggingface.co/baidu/ERNIE-Image)：标准版是 Apache-2.0、8B 单流、FLUX.2 VAE、Ministral-3B，原生 `ErnieImagePipeline`。若 MOSS 的定制实现拖慢主实验，优先换成它。固定 prompt 实验可禁用 prompt enhancer；若只拉核心权重，先核实当前加载器允许以 `pe=None, pe_tokenizer=None` 显式跳过组件。Turbo 是蒸馏模型，不与基础版本合并统计。
- [Lumina-Image 2.0](https://huggingface.co/Alpha-VLLM/Lumina-Image-2.0)：约 2.6B 单流、FLUX.1 VAE 家族与 Gemma 2；若 LongCat 的大文本编码器或反传显存成为瓶颈，可做轻量的可迁移性补充，但不再是“单流 vs 混合流”配对。
- [Ming-Image-0.2-Design](https://huggingface.co/inclusionAI/Ming-Image-0.2-Design)：MIT、2026 年 11 月发布，6B 指 DiT，单 MLLM 权重约 34 GB，另有连接器；偏海报/UI，含 RGBA 路径。本轮通用 RGB/24 GiB 协议先不纳入。[Qwen-Image-2512](https://huggingface.co/Qwen/Qwen-Image-2512) 是 Apache-2.0，但 20B DiT 的 BF16 权重就超过单张 4090；量化或分层卸载属于单独实验。
- [Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1) 是研究许可，不计入本轮宽松权重对照。[HiDream-O1-Image](https://huggingface.co/HiDream-ai/HiDream-O1-Image) 和 [SenseNova-U1.6](https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT) 没有当前算法的 VAE 潜空间；可以另立像素 patch 迁移线，不能作为只换后端的结果。
- SD1.5 旧版 UNet/DDIM 结果留作历史锚点，SD2/XL 未按新协议验证；不把旧脚本的分数混入 flow 主表。如需论文里的代际对照，另开 VP/DDIM 行：共享像素点对、样本和指标，报告各自的有效 SNR/NFE，而非复用数值相同的 sigma。传统几何+OpenCV 补洞是所有基座共用的非学习对照。

## 2. Atlas 权重与复现

根目录 `/sharefiles4/denghaobo/models/AttnDragFrontier/`。新权重来自 ModelScope，只保存 Diffusers 组件和随模型发布的必要代码，不拉示例图或重复 checkpoint。

- `LongCat-Image/`：`meituan-longcat/LongCat-Image`，`40fc80bea5d1c0fbf12342c572f70fa768db86b0`，27.30 GiB。
- `MOSS-Image-Base/`：`OpenMOSS/MOSS-Image-Base`，`1f920e15816c63f25466e4e37cf50647976aa5c2`，25.35 GiB。
- `SANA1.5_1.6B_1024px_diffusers/`：`Efficient-Large-Model/SANA1.5_1.6B_1024px_diffusers`，`df3d2e49fbe2e72c625529bef818efb8d805a406`，9.06 GiB。

使用 `scripts/download_ablation_models.py`；以模型目录里保存的 `source-manifest.json` 为准，重跑沿用其 revision，`.part` 续传。`verified-sha256.json` 是完整性校验结果，不代表 GPU 推理已通过。

三套已全部下载：共 69 个文件、61.71 GiB，SHA-256 均与 ModelScope 清单匹配，safetensors 文件和分片索引已验，无 `.part`。

```bash
ssh Atlas
cd ~/projects/AttnDragFrontier
# 初次/恢复下载在 tmux 中执行；已有下载时不要并发跑第二份。
python3 scripts/download_ablation_models.py
# 离线复查大小、SHA-256、safetensors 文件结构和分片索引。
python3 scripts/download_ablation_models.py --verify-only
```

不占 GPU 的 codec 冒烟（128×128 合成图，不写图片）：激活 `attnflow` 后执行 `OMP_NUM_THREADS=2 python scripts/run_vae_smoke.py --model all --device cpu --size 128`。该命令不加载文本编码器或 DiT。

已在 Atlas CPU 用 FP32 跑完：LongCat 和 Z-Image 的 MAE 都是 0.016353；Klein 为 0.029347，MOSS 为 0.022678，SANA 为 0.010373（像素范围 `[-1, 1]`）。全部 latent 形状正确且输出有限。这只是单张合成渐变的加载与重建检查，不能用于模型排名；三套新模型的 GPU 反演、拖点和梯度还未验证。

## 3. 适配顺序与验收

1. **先加测量入口。** 在 `attnflow/tasks/` 新增 `ablate_backbone.py`；先用 Z-Image、Klein 对齐结果。在 `attnflow/loop.py` 中把纯 VAE 往返、纯反演往返、仅加噪、加噪+拖点、加约束拆成可选模式。`attnflow/geometry.py` 增加统一对齐倍数、保存像素点对；`attnflow/latent.py` 增加确定性格子冲突规则（同目标格取位移样本的中位数代表点，平局按原始索引；source 噪声只加一次）。日志记录投影前后的点数、目标去重数、掩码覆盖率和点位移量。**保留旧 CLI 和行为**，新规则先只用于消融入口。
2. **LongCat：先接无梯度。** 复用 FLUX.1 VAE 的 raw 16 通道编辑空间，调用 DiT 前才 pack 成 64 通道并生成图像/文本位置 ID，输出再 unpack；`velocity` 对齐 `LongCatImagePipeline` 的 `timestep/1000` 和正条件分支。先短 prompt、CFG=1。官方文本流水线与已安装 `LongCatImagePipeline` 都有本地实现；只留缓存文本条件与正在计算的模块在 GPU，关闭文本编码器/VAE 常驻。先和 Z-Image 对照 raw stride 8，再让两个模型在相同 stride 16 的整块拷贝上复跑。
3. **MOSS：后接无梯度。** 以固定 revision 的 `pipeline_moss_image.py` 为实现参考。复用 Klein 的 pack/BN/unpack 单元测试，VAE 和 BN 统计各用原 checkpoint。保留 MOSS 原生的图像 token 在前、文本 token 在后、mask 去 padding、FP32 时间/采样与 BF16 DiT；`velocity` 接原生 scheduler timestep（与 sigma 对应约 `1000*sigma`，不是直接传 `sigma`）。对照原生 shift=5 与训练网格取整，避免重复 shift；同协议主表先用共同 sigma 网格。
4. **SANA：单独验证 stride 32。** 用 `AutoencoderDC` 的 `latent`（不采样），编码乘 scale、解码除 scale。`SanaPipeline` 原生可能调整输入尺寸，对照组禁用 resolution binning。当前 DPM 配置的 `prediction_type=flow_prediction`，主协议按 scheduler 的 sigma 与 timestep 映射验证 Euler 符号和尺度，再测原生 DPM 作为独立对照，不把它当作可直接逆用的多步求解器。
5. **各后端通过门槛才接梯度。** 验收顺序：固定图的 codec 往返（有限且形状正确）→ pack 顺序/坐标/归一化单测 → 原生流水线同条件的单步输出对齐 → 无编辑往返（有/无截断噪声）→ 002 无梯度 → 非零且有限的潜变量梯度及两步差分符号检查。以模型后段的**同类图像特征**作内容 L1；SANA 的线性图像注意力不伪造 QK softmax，图文注意力只是可选对照。长文本/大图放到基线之后；超过显存时先试冻结参数、关闭权重梯度、卸载文本与 VAE、激活 checkpointing。BF16 仍 OOM 要记录，不用静默换 FP8/4-bit 填主表。

## 4. 实验协议与统计

- **复现检查：** 重跑 Flickr `002` 的原尺寸 512×336 历史配置。五模型横向比较另起尺寸协议：保持长宽比，共用 32 对齐的外部 padding，掩码同步变换，记录有效视野，算指标时剔除 padding。主实验长边 512，1024 分辨率为敏感性项。固定 RGB/预处理、点对、prompt、CFG=1、`sigma_max=0.4`、`sigma_copy_min=0.3`、`noise_scale=0.6`，各方向 12 Euler 步（无 CFG/无梯度合计 24 次 DiT 前向）。scheduler 原生时间表、原生 CFG、增加步数分别另列；不能把不同 NFE 的结果当同预算。跨模型固定随机种子和噪声策略，不宣称不同维数或 codec 的噪声张量相同。
- **每个 checkpoint 跑同一套干预：** A 原像素/非学习补洞作参考；B codec 重建；C 反演→回程（不打噪、不拷贝）；D 与 C 相同但只对源区加噪；E 与 D 相同并启用拖点；F 与 E 相同并加内容区特征 L1；G 原版 `consistency_keep` 只在确实有同定义特征的后端做附加对照。`C−B` 看数值反演影响，`E−D` 看拷贝增益，`F−E` 看梯度增益。另外报告 native stride 与匹配网格（FLUX.1 组 stride 16；SANA 边界实验在其它模型也使用 stride 32 的整块拷贝），用于判断是编辑格太粗还是模型补洞能力不足。
- **梯度因素分解：** 先固定同一损失，比较整图与内容 token 掩码；另一个开关控制是否也在潜变量上屏蔽梯度。对比速度修正与固定 sigma 的小步更新，记录 `||Δv||/||v||`、实际更新步长、clip 比例和更新前后 loss；不同骨干的原始 `g_weight` 不直接等价。开发集试 `update_cap` 0.01/0.05/0.2 和 1/2 内步，检查实际步长是否达到 cap，再冻结设置；完整梯度行额外报告前向、反向次数和耗时。
- **样本与指标：** 先用 12 张独立开发图验证流程，再冻结 48 张合成测试参考图，每张用带独立真值的透视/裁剪缺损（覆盖窄楔、宽洞、直线、文字、人像）；同一原图不跨开发/测试。用同一已知变换将输入和目标定义在共同坐标系，单独记录缺损区域和边界带，避免把几何位移算作内容破坏。对合成集以洞区 PSNR 和内容区 MAE 为主指标；SSIM/LPIPS 在统一裁块上只统计有效窗或掩码区域，另报边界带误差、直线偏差。真实 Flickr 固定至少 24 张，按洞宽/图像类型分层，保留区报告同坐标内容保真，缺洞用接缝、结构连续性和匿名盲评。**历史 `mae_hole` 是相对缺损输入的变化量，不是修复质量指标。** 历史单图 3.607→3.596 也不足以证明梯度有效。
- **结果归档与成本：** 调参用种子 42；首轮主表用预注册的 42/43/44，对每图先聚合种子，再按图做配对 bootstrap 95% CI；分层报告洞宽和图像类型，不能只报总体均值。记录运行/失败的分母、空输出/OOM、总 NFE/反传、峰值 VRAM allocated/reserved、预热后每图耗时和 offload 方法。`runs/backbone_ablation/<run_id>/` 产出逐图 JSONL、分组 `summary.csv`、种子/点对/调度器与环境配置；图片留在 Atlas。

梯度设计参考 [DragDiffusion](https://arxiv.org/abs/2306.14435) 的单噪声水平潜变量优化与 [DiffEditor](https://arxiv.org/abs/2402.02583) 的区域引导；当前实验不复刻前者的 LoRA 和跟踪器，也不引入后者的 SDE/time travel，以免另一个算法改动混进基座对照。

**执行优先级：** 双现有模型先把配对协议跑通 → LongCat、MOSS 只上 B–E → SANA 验证网格边界 → 在适配合格的模型上跑 F/G。NFE 和显存差异单独报告；如果同家族没同权重，利用 codec 对照和匹配编辑网格约束解释，不声称隔离了单一架构变量。
