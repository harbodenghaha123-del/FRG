# FRG 协作与同步协议

本文是本仓库的工作规则。人和 Agent 在改代码、同步服务器、或替合作者操作之前，先读本文。

GitHub 仓库：`https://github.com/harbodenghaha123-del/FRG`

## 1. 角色

| 角色 | 称呼 | GitHub | 职责 |
| --- | --- | --- | --- |
| 仓库所有者 | Harbo | `harbodenghaha123-del` | 邀请合作者、保护 `main`、确认首次推送 |
| 合作研究者 | dimanche | `Dimache-LWK` | 在自己的本地和服务器上克隆、修改、同步 |

2026-12-27 已邀请 `Dimache-LWK`，对方已接受，当前权限是 Write。

## 2. 什么叫一致

一致指四处代码停在同一个 git commit：

1. Harbo 的本地克隆
2. Harbo 的 GPU 服务器克隆
3. dimanche 的本地克隆
4. dimanche 的 GPU 服务器克隆

共同基准是 GitHub 上的 `origin/main`。权重、数据集、实验输出图不要求两边目录内容相同，它们不进 git。

检查命令，四处都要能跑：

```bash
git fetch origin
git rev-parse HEAD
git rev-parse origin/main
git status -sb
```

`HEAD` 与 `origin/main` 相同，且工作区干净，这一处才算对齐。四处都对齐，才算这次同步完成。

## 3. 机器分工

每人都有两台机器：

- **本地**：写代码、读文档、让 Agent 改仓库。可以没有 GPU。
- **GPU 服务器**：训练、推理、存权重和数据。

代码只通过 git 在「本地 ↔ GitHub ↔ 服务器」之间走。不用网盘互拷源码，也不用 `scp` 整目录覆盖对方的仓库。

Harbo 当前路径约定：

| 位置 | 路径 |
| --- | --- |
| Windows 本地工作副本 | `C:\Users\ASUS\Desktop\FirstResearch\FRG` |
| Atlas 服务器 | `/home2/denghaobo/projects/FRG` |
| Hera 服务器 | `/home/denghaobo/projects/FRG` |

Atlas、Hera 上原来的 `AttnDrag2Rect`、`AttnDragFrontier` 目录先留作旧副本。新实验从 `FRG` 克隆里的对应子目录跑。旧目录不再作为同步源。

2026-12-27 核对：

- Atlas 访问 `https://github.com` 超时，服务器上不能直接 `git clone` / `git pull`。在 Atlas 能访问 GitHub 之前，服务器同步按这个顺序做：本地先与 GitHub 对齐，再把同一 commit 送到 Atlas。Atlas 恢复访问 GitHub 之后，改回在服务器上 `git pull --ff-only origin main`。
- Hera 已从 GitHub clone 出 `/home/denghaobo/projects/FRG`。之后先试 `git pull --ff-only origin main`。若 GitHub TLS 失败，就和 Atlas 一样，由本地把同一 commit 送过去。

dimanche 的本地路径和服务器路径，等对方确认后补进本节。在那之前，dimanche 把自己的路径写在本地文件 `machines.local.md`，这个文件不提交。

服务器登录方式、密码、内网地址不写进本仓库。各人放在自己本地的说明文件里。

## 4. 每天的同步顺序

开始工作前：

```bash
git checkout main
git pull --ff-only origin main
```

本地改完、准备让别人或服务器看到：

```bash
git status
git add <本次相关文件>
git commit
git push origin main
```

然后到自己的 GPU 服务器：

```bash
cd <服务器上的 FRG 路径>
git pull --ff-only origin main
```

对方收到更新后，同样先 `git pull --ff-only origin main`，再在自己的服务器上 pull。

`pull --ff-only` 失败时停下来，先看是谁的提交还没推，或者是否分叉。不使用 `push --force`，不使用 `reset --hard` 覆盖别人已经推上去的提交。

## 5. 分支

- `main`：双方共享的代码。
- 未完成的改动放在个人分支：`harbo/<题目>` 或 `dimanche/<题目>`。
- 个人分支通过 Pull Request 合进 `main`。
- 不直接在对方的个人分支上改写历史。

只有文档错字这类立刻要共用的小修正，经对方同意后可以直接进 `main`。

## 6. 允许提交和禁止提交

可以提交：

- 源码、脚本、计划文档、小体积 smoke 图
- `requirements.txt` 这类环境说明

不能提交：

- 模型权重、数据集、LoRA 训练缓存
- `save_temp/`、`*.log`、大批量输出图
- 密码、token、私钥、SSH config
- `GPU远程访问说明.md`、`machines.local.md`
- `__pycache__/`、`.pyc`、`.ipynb_checkpoints/`

单文件超过 50 MB 先停下来，改放到服务器，不进 git。

## 7. 邀请 dimanche 加入

1. dimanche 的 GitHub 用户名是 `Dimache-LWK`，已接受 Write 权限邀请。
2. dimanche 在本地 clone 本仓库，再在自己的 GPU 服务器上 clone 同一仓库。
3. 双方各跑一遍第 2 节的检查命令，确认 `HEAD` 相同。
4. dimanche 把自己的本地路径和服务器路径发来后，补进第 3 节。

仓库现在是公开的。能 clone 不等于能 push。要往 `FRG` 推送，必须先成为 collaborator，或由 Harbo 合并对方的 fork PR。默认走 collaborator，不走互相 fork，以免出现两套 `main`。

## 8. Agent 规则

- 先读 `rules.md`，再改三个项目里的代码。
- 默认在本地克隆里改文件。需要 GPU 时，先确认服务器上的 `FRG` 已经 `git pull` 到与本地相同的 commit，再运行。
- 不把服务器密码、token、私钥写进仓库或提交说明。
- 不执行 `git push --force`、`git reset --hard`、`git config` 修改。
- 不把权重和数据集下载进仓库目录后提交。
- 提交前查看 `git status` 和 `git diff`，只加入本次相关文件。
- 用户没有明确要求时，不创建 commit，不 push。

## 9. 首次落地顺序

1. Harbo 把当前三个项目推进 `main`。
2. Harbo 的 Windows 本地以 `FirstResearch\FRG` 为 git 工作副本。
3. Harbo 在 Atlas 上 clone `FRG`，之后 Atlas 用这份克隆跑实验。
4. dimanche 已接受 `Dimache-LWK` 的 collaborator 邀请。
5. dimanche 在本地和自己的服务器上 clone，并回报 `git rev-parse HEAD`。
6. 四处 commit 一致后，旧的非 git 目录只保留备份，不再双向拷贝。
