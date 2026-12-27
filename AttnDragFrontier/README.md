# AttnDragFrontier

新工程在 Atlas 上跑。Windows 本机没有可用 GPU，权重也不在本机。

Z-Image 和 FLUX.2 Klein 的 VAE 往返、拖点和注意力梯度都已在 4090 上跑通。现有实现见 [迁移计划](plan.md)；新增基座的权重、适配顺序和实验协议见 [基座模型消融计划](plan_backbone_ablation.md)。

## 权重

现有运行入口支持以下两套权重：

| 模型 | 路径 | 体积 |
| --- | --- | --- |
| Z-Image | `/sharefiles4/denghaobo/models/AttnDragFrontier/Z-Image` | 19.1 GiB |
| FLUX.2 Klein base 4B | `/sharefiles4/denghaobo/models/AttnDragFrontier/FLUX.2-klein-base-4B` | 14.9 GiB |

不要用 `attn2rect`。那个环境是 torch 2.0.1 和 diffusers 0.27，读不了这两个模型。显卡用 RTX 4090。5090 需要更新的 PyTorch，这个脚本发现没有 4090 会直接退出。

## 1. 把代码同步到服务器

在 Windows 上，于本目录的上一级执行：

```powershell
scp -r .\AttnDragFrontier Atlas:/home2/denghaobo/projects/
```

服务器上的工程目录是 `/home2/denghaobo/projects/AttnDragFrontier`。权重仍留在 `/sharefiles4`，不要再拷一遍。

## 2. 建环境（只做一次）

```bash
ssh Atlas
source /home2/denghaobo/miniconda3/etc/profile.d/conda.sh
conda create -n attnflow python=3.11 -y
conda activate attnflow
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install "diffusers>=0.37" "transformers>=4.51" accelerate safetensors pillow
```

`cu124` 这一版能在 4090 上跑。装完后确认类存在：

```bash
python -c "import torch,diffusers; from diffusers import AutoencoderKL, AutoencoderKLFlux2; print(torch.__version__, diffusers.__version__, torch.cuda.get_device_name(0))"
```

打印的显卡名应包含 `4090`。如果这里是 `5090`，不要继续用这个环境跑，先在脚本里按显卡名选卡（脚本本身会选 4090）。

## 3. 运行

```bash
ssh Atlas
bash /home2/denghaobo/projects/AttnDragFrontier/scripts/run_on_atlas.sh
```

只测其中一个模型，或换一张图：

```bash
bash /home2/denghaobo/projects/AttnDragFrontier/scripts/run_on_atlas.sh --model zimage
bash /home2/denghaobo/projects/AttnDragFrontier/scripts/run_on_atlas.sh --model flux2 --image /sharefiles4/denghaobo/datasets/Flickr1024/1/input/002.png --size 512
```

`--size` 必须是 16 的倍数。不传 `--image` 时用一张程序生成的渐变图，不依赖数据集。

正常输出里每个模型有两行：`latent` 的形状，以及重建 `mae`。Z-Image 的潜变量是 16 通道、边长为输入的 1/8。Klein 打印的是打包之后的 128 通道、边长为输入的 1/16。`mae` 是像素值归一化到 [-1, 1] 之后的平均绝对误差，应远小于 0.1。若是几十这个量级，编码公式错了，先不要接拖点。

## 4. 跑 Z-Image 拖点

环境建好之后：

```bash
bash /home2/denghaobo/projects/AttnDragFrontier/scripts/run_rectangle.sh --steps 12 --max-side 512
```

默认图是 Flickr1024 的 `002.png` 和对应的 `mask_erode`。加上注意力梯度，并改跑 Klein：

```bash
bash /home2/denghaobo/projects/AttnDragFrontier/scripts/run_rectangle.sh --model zimage --guidance --g-weight 150 --steps 12 --max-side 512
bash /home2/denghaobo/projects/AttnDragFrontier/scripts/run_rectangle.sh --model flux2 --guidance --g-weight 150 --steps 12 --max-side 512
```

2026-12-18 在 4090 上，Z-Image 带梯度的内容区 MAE 是 3.61，Klein 是 4.44。两次的 `consistency_keep` loss 都在 1e-4 左右，梯度反传成功，但这个权重对像素的推动还很小。

## 还不能跑的

`region_fill_attn.py` 仍是 SD1.5 的旧入口。LongCat-Image、MOSS-Image-Base 和 SANA 1.5 是新消融候选，现有 `run_rectangle.sh` 尚不支持这三套。Atlas 上可用 `python3 scripts/download_ablation_models.py --verify-only` 离线复查权重文件。开始或恢复下载的命令见 [实验计划](plan_backbone_ablation.md#2-atlas-权重与复现)。
