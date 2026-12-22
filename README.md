# horizon-rs (`mnemon-horizon`)

**English** · [Quickstart](docs/horizon-README.md) · [中文快速上手](docs/zh/horizon-README.md)

`horizon-rs` is the standalone Rust **HorizonDB** engine (`mnemon-horizon`). It stores versioned source records and chunks in unified per-tenant SQLite databases (`horizon.db`), builds an evidence-witnessed structured memory graph (events, facts, directives, threads, and reference-based Views), and exposes both a serverless `--local` CLI and the `/v1/*` HTTP service.

`mnemon-horizon` preserves full CLI, `/v1/*` HTTP ABI, durable operation receipts, LLM consolidation & `model-budget.db` ledger accounting, legacy 3-DB offline migration, and bidirectional SQLite `horizon.db` compatibility with Mnemon v1.0.0.

## Install

```bash
npm install --global @mnemon-dev/mnemon-horizon
mnemon-horizon --version
```

Update an existing npm installation in place:

```bash
mnemon-horizon update
```

Prebuilt static archives for macOS, Linux (`musl`), and Windows (`amd64` & `arm64`) are also published on [GitHub Releases](https://github.com/mnemon-dev/horizon-rs/releases/latest).

## Workspace Crates

| Crate | Purpose |
|---|---|
| `crates/horizon-safety` | Content masking, text bounds, SQLite URI safety, and token usage helpers |
| `crates/localrpc` | Local RPC transport and framing primitives |
| `crates/horizon-llm` | Provider client (OpenAI-compatible, DeepSeek, local), retry/resilience layer, and SQLite `model-budget.db` ledger |
| `crates/horizon-store` | Unified `horizon.db` storage engine, FTS5/BM25 + vector retrieval, timelines, `hz_*` views, operation receipts, and 3-DB migration |
| `crates/horizon-view` | Reference-based `question-*` View store with revision CAS, evidence verification, and View search |
| `crates/horizon-consolidate` | Built-in LLM consolidation and external `/v1/maintain` witness plan validation & execution |
| `crates/horizon-retrieve` | Multi-stage lexical, entity, intent, timeline, and View retrieval pipeline |
| `crates/horizon-workspace` | Multi-tenant workspace coordinator, background consolidation scheduler, and SSE event streams |
| `crates/horizon-api` | `/v1/*` HTTP server, owner & scoped token authorization, and admin token endpoints |
| `crates/mnemon-horizon` | Standalone `mnemon-horizon` CLI (`write`, `consolidate`, `search`, `resolve`, `op`, `serve`, `admin`, `storage`) |

## Build & Test

```bash
cargo build --release --bin mnemon-horizon
cargo test --workspace
npm test --prefix npm/cli
```

Verify the binary version:

```bash
./target/release/mnemon-horizon --version
```

## Documentation

- [Mnemon Horizon Quickstart](docs/horizon-README.md) ([中文](docs/zh/horizon-README.md))
- [Horizon v1 HTTP & CLI Reference](docs/horizon-v1-abi.md) ([中文](docs/zh/horizon-v1-abi.md))
- [Session & Document Ingestion](docs/horizon-session-import.md) ([中文](docs/zh/horizon-session-import.md))
- [Storage Upgrades & Rollback](docs/HORIZON_UPGRADING.md) ([中文](docs/zh/HORIZON_UPGRADING.md))
- [Mnemon 1.x Compatibility](docs/COMPATIBILITY.md) ([中文](docs/zh/COMPATIBILITY.md))

## License

Copyright 2026 Grivn and Mnemon contributors.

Licensed under [GPL-3.0](LICENSE).
