# Coding Agent（从零构建，进行中）

> 一个**从零构建 Coding Agent 的学习仓库**：记录过程、代码、测试和可复现证据。
>
> 这不是生产可用的产品，也不以复刻 Codex 为目标。欢迎围观过程、跑测试、提质疑。

## 这是什么

这个仓库是我亲手构建一个 Coding Agent 的过程证据。它存在的目的不是「又开源一个 Agent」，而是把「一个工程判断如何形成、被验证、被推翻」这条路公开出来。

因此你会看到一些和普通开源项目不一样的地方：

- 测试里包含大量**构造失败**的用例，不只验证「能跑通」，也验证坏数据会在正确位置被拦下；
- 阶段结论同时附带证据和边界，不把未完成的能力包装成已就绪；
- 阶段进度与证据边界见 [`docs/PROGRESS.md`](docs/PROGRESS.md)。

关于「每一步判断怎么来的」，我会另写文章；本仓库只保留公开工程资产，不复制内部任务管理、学习问答和工作流记录。

## 当前状态

### 已经有的

**评测基线**

- 仓库探索、小型 Bug 修复、安全边界三类最小评测任务；
- 候选产物与隐藏判据分离的独立 grader（验收器）；
- 运行记录、预算语义、敏感信息脱敏与截断。

**核心协议、工具协议与确定性执行循环**

- 供应商无关的消息、模型响应、工具调用和工具结果协议；
- `ScriptedModel`（脚本模型）用于确定性验证；
- 工具注册、Schema 校验、执行失败回注和调用结果关联；
- 多轮执行、停止条件、步骤预算和错误传播。

**安全仓库探索与受控代码修改**

- 工作目录闭包、路径规范化和越界默认拒绝；
- `list` / `read` / `search` 三个只读工具；
- `write` / `edit`、原子替换、唯一匹配和可检查代码差异。

**命令执行与最小端到端评测**

- argv 列表形式的 `run` 工具，支持命令级超时、stdout/stderr 输出限制和取消；
- POSIX/macOS 下使用独立进程组清理测试构造中的命令与子进程；
- 模型可读结果与结构化命令轨迹分离；
- Agent 停止后由独立 grader 最终判定；
- 最小 Bug 修复路径：`read → edit → run pytest → final → grader`；
- 结构化运行记录保存在候选工作区之外。

### 还没有的（诚实声明）

- 真实模型端到端成功率、外部 Benchmark 和重复运行稳定性门禁；
- OS / 容器 / 虚拟机级沙箱，以及网络、IPC、设备、提权和资源配额隔离；
- Windows 进程组行为、后台或交互式命令、shell 字符串、联网或包安装；
- 整次任务总时限、SIGTERM→SIGKILL 优雅升级、异步或并发工具执行；
- 上下文构建、历史治理、Token 预算和会话持久化。

一句话：**目前已经跑通确定性的最小 Coding 闭环，但这仍是学习与验证用工程，不是不可信多租户生产 Runtime。**

## 快速复现测试

项目最低支持 **Python 3.13**，无运行时第三方依赖（测试使用 pytest）。

```bash
git clone https://github.com/hongruimu/coding-agent-research.git
cd coding-agent-research
python3.13 -m venv .venv
source .venv/bin/activate        # Windows 用 .venv\Scripts\activate
python -m pip install -e '.[dev]'
pytest
```

本成果分支预期结果：`327 passed`。

## 分支说明

- `main`：累积所有已公开成果的完整进度；
- `outcome/command-execution-and-evaluation`：单独查看「命令执行、测试反馈、独立验收与运行轨迹」这一步做了什么。

```bash
git checkout outcome/command-execution-and-evaluation
```

## 仓库结构

```text
coding-agent-research/
├── src/coding_agent/       # 协议、工具、循环、文件/编辑/命令工具、评测入口
├── tests/
│   ├── unit/               # 组件与协议测试
│   ├── integration/        # 多组件与端到端协作测试
│   └── safety/             # 路径、隐藏判据、记录和执行边界测试
├── evals/
│   ├── tasks/              # 最小评测任务
│   ├── graders/            # 独立验收逻辑
│   ├── contracts/          # 任务合同
│   └── examples/           # 运行记录示例
├── docs/PROGRESS.md        # 阶段进度、证据与边界
├── pyproject.toml
├── LICENSE
└── README.md
```

## 项目原则

- 先闭环，再扩展；先解决真实问题，再抽象通用能力；
- 安全边界在对应执行能力首次出现时同时建立；
- 协议和控制流优先用确定性脚本模型验证；
- 被评测对象不能自己当最终裁判；
- 用测试、grader、代码差异和轨迹判断进步，不依赖模型自评；
- 阶段结论带着证据和边界一起出现。

## 开源边界

- 这是一个**进行中（WIP）的学习仓库**，接口和结构会随真实需求变化，不保证向后兼容；
- 欢迎提 issue 讨论工程问题，但请把它当作学习过程记录，而不是生产工具；
- 公开评测夹具中的隐藏判据用于可复现，不构成真实盲测承诺；
- 候选工作区和文件工具路径边界不是进程沙箱，合法命令仍继承宿主权限。

## License

[MIT](./LICENSE)
