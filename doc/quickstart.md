# 快速开始

本指南帮助你在 5 分钟内完成 Xuanspace 的安装与首次使用。

## 前置条件

| 工具 | 版本要求 | 必需 | 说明 |
|---|---|---|---|
| Python | 3.14.6+ | ✅ 必需 | 不满足版本会给出明确错误提示 |
| Git | 2.x+ | ✅ 必需 | 用于克隆仓库和子模块管理 |
| PDM | 2.x+ | 推荐 | 提供 workspace 自动链接 |
| uv | 0.4+ | 可选 | 快速安装替代方案 |
| pip | 24+ | 备选 | Python 自带，标准方式 |
| CMake | 3.26+ | 按需 | 仅构建 C++ 原生扩展时需要 |
| Ninja | 1.11+ | 按需 | 仅构建 C++ 原生扩展时需要 |

## 安装

### 1. 克隆仓库

```bash
git clone --recurse-submodules https://github.com/xinetzone/xuanspace.git
cd xuanspace
```

### 2. 安装依赖

**mise（推荐）** — 工具版本与任务入口统一声明在根目录 `mise.toml`，一条链路完成工具安装、虚拟环境与依赖准备：

```bash
mise trust
mise install        # 安装 Python 3.14.6 与 uv（版本见 mise.toml）
mise run install    # 创建 .venv 并安装根包、本地子项目与 xs CLI
```

常用任务（`mise tasks` 可列出全部）：

| 任务 | 作用 |
|---|---|
| `mise run install` | 可编辑安装根包、本地依赖包与 xs CLI |
| `mise run fmt` / `mise run lint` | ruff 格式化 / `ruff check` + 格式检查 |
| `mise run typecheck` | mypy 类型检查（范围对齐 CI） |
| `mise run test` / `mise run test:all` | 根测试 / 根测试 + 全部子项目测试 |
| `mise run gate` | 5 个质量门禁脚本（对齐 CI quality job） |
| `mise run doctor` | `xs doctor` 环境诊断 |
| `mise run doc` | `xs doc build` 构建文档 |
| `mise run ci` | 本地复现 CI 主链路 |

不使用 mise 时仍可按原方式安装，以下三种包管理器等价可选：

**PDM（推荐）** — 自动 workspace 链接：

```bash
pdm install
```

**uv（快速）** — 安装速度最快：

```bash
uv pip install -e ".[dev]"
```

**pip（标准）** — Python 自带，无需额外安装：

```bash
pip install -e ".[dev]"
```

### 3. 验证安装

```bash
xs --help
xs --version
```

## 初次使用

### 查看所有子项目

```bash
xs list
```

输出以表格逐行列出各子项目的名称、类型、版本与相对路径，并在末尾汇总项目总数与各类型计数。

### 检查开发环境

```bash
xs doctor
```

该命令会报告 Python 版本、包管理器可用性、CMake/Ninja 版本、Sphinx 版本等。

### 创建你的第一个项目

```bash
# 创建纯 Python 库
xs new --type python my-first-lib

# 查看创建结果
xs list
```

### 构建文档

```bash
# 构建 HTML 文档
xs doc build

# 启动本地预览（默认端口 8000）
xs doc serve
```

## 下一步

- 查看 [架构设计](architecture.md) 了解项目整体设计
- 查看 [构建系统](build-system.md) 了解构建工具链
- 查看 [CLI 参考](cli/index.md) 了解所有可用命令
- 查看 [贡献指南](contributing.md) 参与项目开发