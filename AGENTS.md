# Notes for agents and contributors

A synthesizer engine that plays small JSON patches, and the tools that make such patches from the sound of other synthesizers. Three crates: `simulacrum-core` (the engine), `simulacrum-abi` (the engine as WebAssembly) and `simulacrum-foundry` (the tools and the `simulacrum` command).

Read [README.md](README.md) first: it says what exists today. Do not use or document something that is only planned in [PLAN.md](PLAN.md).

## Rules

- **No unsafe code in the engine.** `simulacrum-core` forbids it.
- **The engine allocates nothing while it plays.** Build what it needs beforehand.
- **The engine builds without the standard library.** CI checks that, also for a microcontroller and for the web.
- **Patches hold no recorded sound.** Do not add samples or a maker's own files to `library/`.

## Before you push

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --locked
cargo check -p simulacrum-core --no-default-features --locked
cargo test --workspace --locked --no-fail-fast
```

These are the commands of [the CI workflow](.github/workflows/ci.yml). With the target `wasm32-unknown-unknown` installed, build the web module and try it:

```sh
cargo build -p simulacrum-abi --release --locked --target wasm32-unknown-unknown
node scripts/smoke-test-wasm.mjs
```
