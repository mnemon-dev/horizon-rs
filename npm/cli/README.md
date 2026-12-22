# Mnemon Horizon CLI (`@mnemon-dev/mnemon-horizon`)

This package installs the native `mnemon-horizon` standalone versioned memory graph & `/v1/*` HTTP / `--local` SQLite database engine. It supports x86-64 and ARM64 on macOS, Linux (static `musl`), and Windows with Node.js 20 or newer.

本包安装原生 `mnemon-horizon` 独立结构化记忆图谱与 `/v1/*` HTTP / `--local` SQLite 数据库引擎。支持 macOS、Linux（静态 `musl`）和 Windows 的 x86-64 与 ARM64 架构，需要 Node.js 20 或更高版本。

```bash
npm install --global @mnemon-dev/mnemon-horizon
mnemon-horizon --version
```

Run `mnemon-horizon update` to update an npm installation in place. Existing `horizon.db` tenant stores remain intact.

通过 npm 安装后可运行 `mnemon-horizon update` 原地升级，现有 `horizon.db` 数据保持不变。

[Documentation](https://github.com/mnemon-dev/horizon-rs/blob/main/docs/horizon-README.md) · [中文文档](https://github.com/mnemon-dev/horizon-rs/blob/main/docs/zh/horizon-README.md)
