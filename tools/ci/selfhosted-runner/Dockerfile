# Ubuntu 26.04 KVM-ready self-hosted GitHub Actions runner for SexOS.
# Preinstalls Rust nightly, QEMU/KVM userspace, sccache, and sexbuild cache hooks.
FROM ubuntu:26.04

ARG RUNNER_VERSION=2.338.2
ARG RUST_TOOLCHAIN=nightly-2026-07-22
ARG SCCACHE_VERSION=0.10.0
ENV DEBIAN_FRONTEND=noninteractive LANG=C.UTF-8

RUN rm -f /var/lib/man-db/auto-update \
 && apt-get update -qq \
 && apt-get install -y -qq --no-install-recommends \
      ca-certificates curl git git-lfs jq sudo unzip zip xz-utils zstd file lsb-release \
      build-essential pkg-config python3 python3-pip python3-venv python3-pil ruby \
      ripgrep clang lld llvm wabt nasm musl-dev cmake ninja-build meson acpica-tools \
      mtools gdisk dosfstools xorriso qemu-system-x86 qemu-utils genisoimage udftools \
      fdisk e2fsprogs ffmpeg libavcodec-dev libavformat-dev libavutil-dev libswscale-dev \
      openssh-server openssh-sftp-server \
 && rm -rf /var/lib/apt/lists/*

# Install sccache for cross-job Rust object caching alongside sexbuild's Merkle CoW cache.
RUN arch="$(dpkg --print-architecture)" \
 && case "$arch" in \
      amd64) sc_arch="x86_64-unknown-linux-musl" ;; \
      arm64) sc_arch="aarch64-unknown-linux-musl" ;; \
      *) echo "unsupported arch: $arch" >&2; exit 1 ;; \
    esac \
 && curl -sSfL "https://github.com/mozilla/sccache/releases/download/v${SCCACHE_VERSION}/sccache-v${SCCACHE_VERSION}-${sc_arch}.tar.gz" \
    | tar -xz --strip-components=1 -C /usr/local/bin "sccache-v${SCCACHE_VERSION}-${sc_arch}/sccache" \
 && chmod 0755 /usr/local/bin/sccache

RUN groupadd -f kvm \
 && useradd -m -s /bin/bash -G kvm runner \
 && echo 'runner ALL=(ALL) NOPASSWD:ALL' > /etc/sudoers.d/runner \
 && chmod 0440 /etc/sudoers.d/runner \
 && mkdir -p /opt/sexos-runner /var/cache/sexos-ci/sexbuild /var/cache/sexos-ci/sccache /var/cache/sexos-ci/cargo-home \
 && chown -R runner:runner /opt/sexos-runner /var/cache/sexos-ci

USER runner
WORKDIR /opt/sexos-runner
ENV PATH=/home/runner/.cargo/bin:/usr/local/bin:$PATH

RUN curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain none \
 && rustup toolchain install "$RUST_TOOLCHAIN" --profile minimal -c rust-src -t x86_64-unknown-none \
 && rustup default "$RUST_TOOLCHAIN"

RUN arch="$(dpkg --print-architecture)" \
 && case "$arch" in \
      amd64) r_arch="x64" ;; \
      arm64) r_arch="arm64" ;; \
      *) echo "unsupported arch: $arch" >&2; exit 1 ;; \
    esac \
 && curl -sSfL "https://github.com/actions/runner/releases/download/v${RUNNER_VERSION}/actions-runner-linux-${r_arch}-${RUNNER_VERSION}.tar.gz" \
    | tar -xz -C /opt/sexos-runner

COPY --chown=runner:runner setup_runner.sh /opt/sexos-runner/setup_runner.sh
RUN chmod 0755 /opt/sexos-runner/setup_runner.sh

ENTRYPOINT ["/bin/bash", "-c", "/opt/sexos-runner/setup_runner.sh --platform linux --cache-dir /var/cache/sexos-ci --runner-dir /opt/sexos-runner --labels \"${RUNNER_LABELS:-self-hosted,linux,x64,ubuntu-26.04,sexos-fast}\" --max-cache-gib \"${MAX_CACHE_GIB:-32}\" && exec /opt/sexos-runner/run.sh"]
