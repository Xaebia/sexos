# Out-of-tree SexOS app template (`hello-sdk`)

See [docs/sdk/APP_SDK_PACKAGING.md](../../docs/sdk/APP_SDK_PACKAGING.md) for the full
scaffold -> build -> sign -> catalogue -> graft -> upgrade -> prune workflow.

Quick start from the repository root:

```sh
cargo run --manifest-path tools/sexpkg/Cargo.toml -- scaffold /tmp/my-widget widget --version 1.0 --grant network
```
