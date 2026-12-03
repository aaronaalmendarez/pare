# Security Policy

## Local-First Design

- `pare` makes **zero outbound network calls** of its own and collects zero telemetry.
- `pare proxy` binds to loopback (`127.0.0.1:4141`) by default and refuses to bind a non-loopback address unless `--auth-token` / `PARE_PROXY_TOKEN` is set.
- `pare` uses **zero third-party runtime crates** (pure Rust `std` only), minimizing supply-chain attack surface.

## Reporting a Vulnerability

If you discover a security issue (such as a proxy auth bypass, path traversal in recall storage, or prompt-injection bypass in shell/tool output), please open a private security advisory on GitHub rather than a public issue, and include minimal reproduction steps.
