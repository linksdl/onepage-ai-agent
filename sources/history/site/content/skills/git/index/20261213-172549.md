+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Git"
skill_id = "git"
level = "基础"
status = "mastered"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 17:25"
version = 4
description = "Git 工程实践：对象模型、分支与 rebase/merge、冲突解决、PR 评审、reflog 恢复、submodule/worktree 与仓库协作规范。"
math = false
+++

# Git

> **等级**：基础 ｜ **子领域**：工具使用 ｜ **技能 ID**：`git`

## 技能概述

Git 是分布式版本控制系统：每个仓库都保存完整历史，提交是内容快照而非文件差异补丁。理解 Git 的关键不是背命令，而是理解 **blob/tree/commit/ref/HEAD/index/worktree** 之间的关系。工程上最重要的是稳定分支模型、干净提交历史、可回滚性和高质量代码评审。

主线是：**工作区 → 暂存区 → 提交对象 → 分支引用 → 合并/变基 → 评审与发布**。

```mermaid
flowchart LR
    W[工作区工作树] -->|git add| I[暂存区 index]
    I -->|git commit| C[提交对象 commit]
    C --> R[分支引用 refs/heads]
    R --> M[merge / rebase]
    M --> PR[Pull Request 评审]
    PR --> REM[远端 main/release]
```

## 对象模型

| 对象 | 作用 | 直觉 |
| --- | --- | --- |
| blob | 文件内容 | 不保存文件名 |
| tree | 目录结构 | 记录文件名到 blob/tree 的映射 |
| commit | 一次快照 | 指向 tree，并记录父提交、作者、message |
| tag | 指向特定对象的名字 | 轻量标签或带签名注释标签 |
| ref | 指向提交的别名 | branch、HEAD、remote-tracking ref |

`HEAD` 通常指向当前分支；detached HEAD 表示直接指向某个提交。index 是“下一次提交要包含什么”的 staging 区域，很多“文件改了但没提交”的问题都是工作区、index、HEAD 三者不同步。

## 分支模型

常见实践：

- **main/trunk**：稳定可发布分支；
- **feature branch**：从 main 切出，承载单一变更；
- **release branch**：版本冻结与修复；
- **hotfix**：从生产版本紧急修复。

选择策略时，关键是减少长期分叉。小团队常用 trunk-based development：短分支、频繁合并、强 CI；开源项目常用 PR 分支模型。长期分支会带来重复冲突和“合并债”。

## merge 与 rebase

| 方式 | 历史形态 | 优点 | 风险 |
| --- | --- | --- | --- |
| merge | 保留分叉与合并节点 | 不改写提交，适合公共分支 | 历史可能杂乱 |
| rebase | 把提交线性搬到新基点 | 历史干净，便于审阅 | 改写提交 hash，公共分支慎用 |
| squash merge | PR 合成一个提交 | main 历史简洁 | 细粒度历史丢失 |

经验规则：**私有分支可 rebase，公共分支不 rebase**。已经推送且他人基于其工作的提交，不应随意改写。

冲突解决步骤：

1. `git status` 找到 unmerged 文件；
2. 阅读冲突标记，理解双方意图；
3. 选择保留、组合或重写，不要机械删标记；
4. 运行测试、类型检查或构建；
5. `git add` 标记已解决，再继续 merge/rebase。

## PR 与代码评审

高质量 PR 应满足：

- 一个 PR 只解决一个问题，标题和描述说明动机、方案、影响面；
- 变更尽量小，重构与功能改动分离；
- 包含测试、迁移说明、回滚策略；
- CI 通过后再请求评审；
- 评审关注正确性、边界条件、可维护性、安全与可观测性，而非只抠格式。

评审意见可分优先级：blocking（必须改）、suggestion（建议）、nit（可选）。作者回应时最好逐条说明“已改/为何不改”。

## 常用恢复手段

| 场景 | 工具 | 注意 |
| --- | --- | --- |
| 撤销未暂存修改 | `git restore <file>` | 会丢弃工作区改动 |
| 取消暂存 | `git restore --staged <file>` | 不影响工作区内容 |
| 修改最后一次提交 | `git commit --amend` | 仅用于未共享提交 |
| 回退已提交变更 | `git revert <commit>` | 新增反向提交，适合公共分支 |
| 重置本地分支 | `git reset --soft/--mixed/--hard` | `--hard` 会丢工作区改动 |
| 找回“丢失”提交 | `git reflog` | 本地 reflog 有保留期限 |
| 查找引入 bug 的提交 | `git bisect` | 需要可自动化判定好坏 |

## 高级主题

- **submodule**：把另一个仓库作为子目录引入，主仓库只记录子模块提交 hash。优点是版本锁定明确，缺点是协作心智负担高；需掌握 `git submodule update --init --recursive`。
- **subtree**：把外部仓库内容并入当前仓库历史，协作更轻但同步方向需明确。
- **worktree**：同一仓库多工作树，适合同时处理多个分支或比对版本。
- **LFS**：大文件用指针替代，需团队统一安装与配置。
- **hooks**：提交前检查、提交信息规范、服务端权限；不要把关键校验只放本地 hook。
- **签名提交**：用 GPG/SSH 签名提高来源可信度，适合发布分支与关键仓库。

## 工程规范建议

- 提交信息采用约定式格式：`feat:`、`fix:`、`docs:`、`chore:`、`refactor:`。
- 每个提交尽量可通过构建与测试；不要提交半成品。
- 合并前确认远端最新状态，避免把过期分支强推。
- 对敏感信息使用 `.gitignore` 与 secret scanning；一旦泄露，轮换密钥比删提交更重要。
- 对自动化部署仓库，保护 main 分支并要求 PR + CI。
- 长任务中保存清晰 commit 粒度，便于 bisect 和回滚。

## 面试追问链

1. **Q**：Git 提交是差异还是快照？
   **A**：Git 提交记录的是项目树的快照，同时包含父提交指针。差异是通过比较相邻快照即时计算出来的，这也是 Git 分支和合并灵活的原因。

2. **Q**：什么时候用 rebase，什么时候用 merge？
   **A**：私有分支为了线性历史可 rebase；公共分支或多人已基于其工作的提交不应 rebase，应用 merge 保留历史完整性。团队若使用 squash merge，也要明确规则。

3. **Q**：`git reset --hard` 为什么危险？
   **A**：它会移动 HEAD/分支指针并清空 index 和工作区中未提交的改动，未被其他 ref 或 reflog 保护的改动可能很难找回。执行前应先 `git status` 或备份。

4. **Q**：PR 已经合入后发现有问题，应该改历史还是 revert？
   **A**：公共分支优先 revert，因为它新增反向提交、历史可追溯且不影响他人已有引用。只有明确未共享或团队约定允许时才改写历史。

5. **Q**：submodule 为什么容易踩坑？
   **A**：主仓库只保存子模块 commit hash，不自动包含子模块内容；克隆、切换分支、更新远端都需要额外命令，忘记初始化会导致目录为空或版本不一致。


<!-- course-integrated:foundation-of-embodied-ai -->
## 课程精讲整合：Git 基础（整合自《具身智能基础》主题 13，与上文基础讲解互补）

> 本节把公开课程《具身智能基础》主题 13「Git 基础」的讲义实质内容消化整理后整合进来，与上文的知识体系互补（保留原文全部内容）。完整推导与案例见文末课程链接。

### 1. Git 是什么：四个区域与基本命令
- **Git 是分布式版本控制系统（Version Control System, VCS）**。它记录代码的修改历史，使你能够比较版本、恢复旧版本、在独立分支上尝试新算法，并与团队成员合并工作。

### 1.3 理解工作区、暂存区、本地仓库、远程仓库
- 一个 Commit 可以理解为项目在某个时刻的一份版本快照；其哈希 ID 用于唯一标识该提交。工作区修改若未提交，**不会因为执行 `git push` 就自动上传**。

### 3. 唯一完整工作流：从 Clone 到 Pull Request
- 这是整份教程**唯一按操作顺序完整展开**的日常工作流，替代旧版中“本地项目”“多人协作”“完整科研工作流”和“新手路线”的重复示例。

### 3.1 开始前确认
- 假设 GitHub 上已存在 `robot-policy` 仓库，你有推送分支的权限；默认主分支是 `main`。若尚无远程仓库，请在第二部分第 6 章学习 `git init` 和连接 GitHub。克隆公共仓库可使用 HTTPS；推送时需完成 GitHub 认证（Credential Manager、合适的令牌或配置 SSH）。

### 首次推送该功能分支
- 然后在 GitHub 页面从 `feature/pose-estimation` 向 `main` 发起 Pull Request，等待检查与审阅；合并后，在本地执行 `git switch main` 与 `git pull --ff-only` 获取更新。**不要用没有写入权限的开源上游仓库练习 push**；必要时先 Fork。

### 3.3 分清哪些步骤是本地的
- `git add` 只更新暂存区，`git commit` 只创建本地历史，`git push` 才向远程上传提交；GitHub PR 是审阅与合并请求，不等于本地 `git commit`。未提交的工作区改动不会被 `push` 发送。

### 4.3 查看提交图
- 建议经常组合使用 `git status`、`git diff`、`git log --oneline --graph --all`。每次提交前，先确认没有误加入临时文件、模型权重或敏感信息。

### 5.1 更新本地仓库：Fetch 与 Pull
- `pull` 相当于先 `fetch`，再按配置采用 `merge` 或 `rebase` 整合。为了避免不期望的自动合并，新手在更新稳定分支时可以用：
- **注意**：在开源项目原仓库上通常没有推送权限。想提交自己的修改，可以先 Fork 到个人 GitHub，再克隆自己的 Fork，或者在团队仓库中通过授权分支发起 Pull Request。

### 5.2 提交前的三项检查
- 3. 不提交密码、私钥、模型权重、大规模数据或训练输出；`.gitignore` 与 Git LFS/DVC 详见第 9 章。

### 5.3 最小恢复动作
- 误将文件加入暂存区时，可执行 `git restore --staged FILE`，它只取消暂存、不删除工作区改动。需要放弃修改或撤销共享提交时，先看第 8 章的风险对照表。

### 6.1 从零初始化一个科研项目
- 在 GitHub 创建**不带初始化文件的空仓库**，然后参照 6.3 配置 `origin` 并首次推送。已有仓库使用 `git clone`，不要重复 `git init`。

### 6.2 配置 SSH 密钥
- 在 GitHub 网页进入 **Settings → SSH and GPG keys → New SSH key**，粘贴公钥并保存。注意：`id_ed25519` 是私钥，**绝不能上传或公开**；只能分享 `id_ed25519.pub`。

### 6.3 将本地项目上传到 GitHub
- 在 GitHub 网站创建一个名为 `robot-policy` 的**空仓库**；如果本地已经提交过代码，先不要在网页上添加 README、`.gitignore` 或 License，避免产生两份独立初始历史。

### 6.4 从 GitHub 下载开源项目
- `clone` 会下载仓库历史、创建项目目录，并默认配置 `origin` 远程仓库。克隆后无需再次 `git init`。

### 7. 分支、团队协作与冲突处理
- 分支允许你同时维护稳定版本和实验性代码。例如 `main` 保存稳定 PPO，`feature/sac` 用于新的 SAC 实现：

### 7.1 查看、创建与切换分支
- Git 在切换分支时会更新工作区文件；如果未提交的修改与目标分支冲突，切换会被阻止。应先提交或使用 `git stash`。

### 7.4 上传分支并创建 PR
- 在 GitHub 仓库页面创建 Pull Request，通常以 `feature/pose-estimation` 为源分支、`main` 为目标分支。团队成员可以在 PR 中检查差异、审阅、讨论、运行 CI 测试，最后合并。

### 7.6 VS Code 解决冲突
- VS Code 的 Merge Editor 可以比较当前版本、传入版本和合并后的结果。无论通过图形界面还是终端解决，最终都应运行测试，尤其是奖励函数、动作尺度、机器人坐标系等难以仅凭文本差异判断的代码。

### 8.3 已 commit，尚未共享：撤销提交并保留改动
- **`reset --hard` 是破坏性操作。** 执行前务必确认代码、实验结果和未提交内容不需要保留。

### 8.4 已 push / 其他人可能已拉取：用 Revert
- `revert` 创建一个新的提交，尝试抵消某个旧提交所引入的改动，保留可审计的共享历史。若修改已经与后续提交交织在一起，可能需要解决冲突。

### Optional IDE state
- **根据项目调整规则**：例如某些项目确实需要跟踪小型测试权重，或者共享部分 `.vscode/` 配置，不应机械地全部忽略。

### 9.2 `.gitignore` 的作用范围
- 规则主要影响**尚未跟踪**的文件。若 `checkpoint.pt` 以前已经被 Git 跟踪，即使现在写了 `*.pt`，它也不会自动退出版本控制。
- 这不会清除历史提交中的旧副本。若意外上传 API Key、口令或其他机密，应该立即撤销/轮换凭据，并评估是否需要清理公开历史。

### 9.4 何时选择 Git LFS、DVC 或对象存储？
- DVC 可以对数据目录执行 `dvc add datasets/trajectories`，Git 提交生成的 `.dvc` 元数据及忽略规则；同时必须配置并同步 DVC 远程存储，才能让其他机器获取实际数据。**不要误认为安装 LFS 或 DVC 就自动提供无限远程空间。**

### 10.3 查看某个提交、追踪某行代码
- `git blame` 在追踪“奖励缩放何时被修改”“哪个提交改变了控制频率”时很实用，但它是定位历史的工具，不等于判断责任。

### 10.4 查看所有分支
- 远程跟踪分支（`remotes/origin/...`）代表本地记录的远程状态；执行 `git fetch` 可以更新这些记录。

### 11.3 把代码、配置和大文件管理分开
- - **机器人部署**：在发布稳定控制策略时，可创建 Tag（如 `v1.0-deploy`）并记录对应的控制参数和硬件版本。

### 11.4 一个实验至少应关联哪些版本信息？
- 一次仿真或真机实验应绑定：**完整 Commit ID、工作区是否干净、配置文件、随机种子、依赖与仿真器版本、数据集版本/校验和、模型 checkpoint 哈希**。真机还应注明机器人 URDF/固件/相机外参/控制频率等可能影响结果的配置。
- Commit ID 只定位已提交的代码；若 `git status` 仍显示修改，必须补充 Patch 或先建立可追踪提交。它不代替数据和环境管理。

### 解决可能出现的冲突并测试
- **不要为了消除报错直接 `git push --force`**；这可能覆盖别人的提交。

### 12.5 常见错误处理原则
- 遇到不熟悉的 Git 报错时，先运行 `git status`，阅读 Git 给出的后续操作提示，再判断是处于 merge、rebase 还是普通状态。不要在不清楚仓库状态时连续执行 `reset --hard`、`clean -fd` 或强制推送。

### 13. VS Code 中的 Git 界面
- VS Code 的 Diff Editor 会直观显示删除和新增的行。对于涉及多文件配置的强化学习实验，在提交前检查一次完整 Diff，通常可以发现意外的超参数修改。
- **推荐搭配**：终端更适合准确输入和记录 Git 命令；VS Code 更适合比较改动、定位冲突、审查大段代码。

完整推导、公式与配套实验见课程原文：[Git 基础 · 课程主页](https://github.com/zengxiong111/Foundation_of_Embodied_AI)（CC BY 4.0 · Xiong Zeng and contributors）。

## 推荐学习资源

- [Git 官方文档](https://git-scm.com/doc)
- [Pro Git 中文书](https://git-scm.com/book/zh/v2)
- [GitHub Flow](https://docs.github.com/en/get-started/using-github/github-flow)
- [Conventional Commits](https://www.conventionalcommits.org/)
- [Oh Shit, Git!?!](https://ohshitgit.com/)

## 关联技能点

→ `docker`、`k8s`、`mlops`、`tracing`、`eval-protocol`、`harness`
