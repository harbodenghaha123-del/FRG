# FRG

矩形化研究的共享代码仓库，方便本地、GPU 服务器和合作者之间同步。

## 目录

| 目录 | 内容 |
| --- | --- |
| `AttnDrag2Rect/` | SD1.5 上的整图矩形化拖点 |
| `AttnDragFrontier/` | 同一套整图矩形化，换到 Z-Image、FLUX.2 Klein 等基座 |
| `AttnDragPiecewise/` | 阈值分段矩形化：先收到 piecewise 边界，再 inpainting |

三条路线的方法流程、共同点和当前进度见 [overview.md](overview.md)。协作和同步协议见 [rules.md](rules.md)。开始改代码或让 Agent 工作之前，先读这两份文件。

## 不放进本仓库的东西

- 模型权重、数据集、LoRA 训练中间结果
- `save_temp/` 这类 latent 导出
- 服务器密码、SSH 配置、内网地址说明
- 大批量实验输出图

这些留在各自的 GPU 服务器上。代码以本仓库的 `main` 为准。

## 克隆

```bash
git clone https://github.com/harbodenghaha123-del/FRG.git
cd FRG
```
