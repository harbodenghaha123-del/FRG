# AttnDragPiecewise

这是矩形化研究的第三条路线。前两条分别是：

- `AttnDrag2Rect`：SD1.5 上的整图矩形化拖点。
- `AttnDragFrontier`：同一套整图矩形化，换到 Z-Image、FLUX.2 Klein 等前沿基座。

本路线只改目标 mask。输入仍是拼接图和内容 mask `M_content`。先按阈值画出 piecewise rectangular boundaries mask `M_pw`，再用现在的一步 copy-paste 拖点，把内容收到 `M_pw`，得到洞外为 0 的 `I_pw`。阶段二读取 `I_pw` 和 `M_inpaint = 1 - M_pw` 做 diffusion inpainting，再合成完整矩形图。第一版两阶段都用同一套 Z-Image 基座；只有阶段二补洞不够时，才把阶段二换成另一套模型。

设计理解见 [design.md](design.md)。后续施工顺序见 [plan.md](plan.md)。

参考论文：`C:\Users\ASUS\Desktop\论文集\矩形化\Content-Preserving_Image_Stitching_With_Piecewise_Rectangular_Boundary_Constraints.pdf`。论文用网格迭代优化边界；本路线沿用现有方法的一步 copy-paste。

当前目录只放设计与计划。代码从 `plan.md` 的第 1 步开始写，几何部分先在本机 CPU 上验收，拖点和 inpainting 再到 Atlas 上跑。
