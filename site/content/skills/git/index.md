+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Git"
skill_id = "git"
level = "基础"
status = "mastered"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 17:18"
version = 3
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
## 课程拓展：Git 基础（整合自《具身智能基础》）
> 本节整合公开课程《具身智能基础》主题 13「Git 基础」的独到讲解脉络，与上文基础讲解互补；来源见文末资源。
**讲义知识脉络**（课程展开顺序，可作为深入学习的路线）：
`Git 使用教程：30 分钟必学与科研进阶参考`、`第一部分：30 分钟必学`、`1. Git 是什么：四个区域与基本命令`、`1.1 Git 能解决哪些问题？`、`1.2 Git、GitHub、GitLab 和 VS Code`、`1.3 理解工作区、暂存区、本地仓库、远程仓库`、`1.4 最先记住的 10 个命令`、`2. 安装与最小配置`、`2.1 安装 Git`、`2.2 设置提交者身份`、`2.3 统一新仓库默认分支名`、`3. 唯一完整工作流：从 Clone 到 Pull Request`、`3.1 开始前确认`、`3.2 克隆、修改、检查、提交并发起 PR`、`第一次下载仓库（只执行一次）`、`从最新 main 开始一个独立任务`、`修改已有源码后，检查即将提交的内容`、`首次推送该功能分支`、`3.3 分清哪些步骤是本地的`、`4. 用 Status、Diff 与 Log 检查改动`、`4.1 查看工作区状态`、`4.2 比较代码`、`4.3 查看提交图`、`5. 更新远程代码与提交前安全检查`

**讲义核心判断**：
- 注意：在开源项目原仓库上通常没有推送权限。想提交自己的修改，可以先 Fork 到个人 GitHub，再克隆自己的 Fork，或者在团队仓库中通过授权分支发起 Pull Request。
- 基本原则：本地未共享的历史可以谨慎 reset；共享历史优先 revert。
- 重要：Commit ID 只标记已经提交的代码状态。如果实验启动时存在未提交修改，仅保存哈希并不能完整复现。正式运行前请检查 git status，必要时记录补丁或先建立实验提交。

完整推导、公式与案例见课程原文：[Git 基础 · 课程主页](https://github.com/zengxiong111/Foundation_of_Embodied_AI)（CC BY 4.0 · Xiong Zeng and contributors）。

## 推荐学习资源

- [Git 官方文档](https://git-scm.com/doc)
- [Pro Git 中文书](https://git-scm.com/book/zh/v2)
- [GitHub Flow](https://docs.github.com/en/get-started/using-github/github-flow)
- [Conventional Commits](https://www.conventionalcommits.org/)
- [Oh Shit, Git!?!](https://ohshitgit.com/)

## 关联技能点

→ `docker`、`k8s`、`mlops`、`tracing`、`eval-protocol`、`harness`
