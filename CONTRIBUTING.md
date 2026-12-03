# Contributing to `pare`

Contributions are welcome: bug reports, new language or runner support, edge-case test fixtures, and performance improvements.

## Core Design Rules

Before opening a pull request, keep these invariants in mind:

1. **Zero external runtime dependencies.** `pare` compiles using only the Rust standard library (`std`). Do not add crates to `[dependencies]` in `Cargo.toml`.
2. **Never rewrite kept lines.** Every line that survives filtering must match the input byte-for-byte. Folded lines must always remain recoverable via `pare recall`.
3. **Never drop diagnostics.** Compiler errors, test failures, stack traces, panics, and non-zero exit diagnostics must always stay in view.
4. **Never break prompt caching.** In `pare proxy`, previously sent turns stay untouched by default; only newly appended tool results are compressed.

## Local Development

Requires Rust 1.75 or newer:

```bash
# Run the full unit + integration test suite
cargo test --release

# Build the optimized single binary
cargo build --release
./target/release/pare --version
```

## Submitting a PR

- Keep pull requests focused on one change.
- Add a regression test in `tests/integration.rs` or the relevant module under `src/`.
- Verify `cargo test --release` passes with zero warnings before submitting.
