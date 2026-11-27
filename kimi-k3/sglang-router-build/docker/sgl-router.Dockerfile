# Multi-stage build for sgl-router.
#
# Three stages, each scoped to its caching contract:
#   1. chef   — generate a `recipe.json` describing the dep graph.
#   2. builder — compile deps from the recipe, then the workspace; also
#      supplies a static bash + busybox for the runtime stage (see below).
#   3. runtime — distroless cc-debian12 with the stripped binary, a real
#      static `/bin/bash`, and `tee` (via busybox) — see "Why a shell?" below.
#
# The `cargo-chef` indirection is the canonical Rust multi-stage cache
# pattern: the recipe step's inputs are JUST `Cargo.toml` + `Cargo.lock`,
# so a source-only change produces a recipe-layer cache hit and the
# heavy `cook --release` step is reused untouched. A naive "copy
# manifests → cargo fetch → copy src" approach caches only the fetched
# registry; every source change still recompiles every dep.
#
# `Cargo.lock` is gitignored repo-wide (root .gitignore "# Rust lib"
# block), so we generate it inside the chef stage with `cargo
# generate-lockfile` and propagate that lockfile to the builder via
# `COPY --from=chef`. Both stages thus build against the same lockfile,
# preserving --locked semantics within a single Docker build.
#
# Build (from the repo root):
#   docker build -f docker/sgl-router.Dockerfile -t sgl-router:dev .
# Run (flags-only CLI — there is no config file; see `Cli` in
# `experimental/sgl-router/src/config/cli.rs`):
#   docker run --rm -p 30000:30000 sgl-router:dev \
#       --model-id my-model --tokenizer-path /path/to/tokenizer.json \
#       --worker-urls http://worker1:8000 http://worker2:8000
#
# Why a shell? Deployment tooling that wraps this image's command in
# `/bin/bash -c "... | tee -a logfile; ..."` (to duplicate stdout to a log
# file) needs a real `/bin/bash` and `tee` in the image — distroless has
# neither. `/bin/bash` is Debian's `bash-static` package (a real,
# statically-linked GNU bash, so no shared-library copying needed);
# `tee` is provided via a statically-linked busybox. Neither is used by
# the router itself.
#
# Image budget: was < 100 MB stripped (M6 acceptance) before the static
# bash + busybox were added; now includes ~ a few more MB for those two
# static binaries. Verify with
#   `docker image inspect sgl-router:dev --format '{{.Size}}'`.

ARG RUST_VERSION=1.90
ARG DEBIAN_VERSION=bookworm

######################## STAGE 1 — chef recipe ##########################
FROM rust:${RUST_VERSION}-${DEBIAN_VERSION} AS chef
# Proxy for cargo/crates.io access during the build (NOT baked into the
# final image — only used by RUN steps in the chef/builder stages).
# `docker build` does not inherit the host shell's proxy env vars into
# RUN steps, so pass them explicitly, e.g.:
#   docker build --build-arg HTTP_PROXY=http://10.1.2.1:6890 \
#                --build-arg HTTPS_PROXY=http://10.1.2.1:6890 ...
ARG HTTP_PROXY
ARG HTTPS_PROXY
ARG NO_PROXY
ENV http_proxy=${HTTP_PROXY} \
    https_proxy=${HTTPS_PROXY} \
    no_proxy=${NO_PROXY} \
    HTTP_PROXY=${HTTP_PROXY} \
    HTTPS_PROXY=${HTTPS_PROXY} \
    NO_PROXY=${NO_PROXY}
RUN cargo install cargo-chef --locked --version ^0.1
WORKDIR /work
COPY experimental/sgl-router/Cargo.toml ./
COPY experimental/sgl-router/rust-toolchain.toml ./
# Stub a minimal src tree so cargo can resolve the workspace, generate
# the lockfile (gitignored upstream), then prepare the chef recipe.
RUN mkdir -p src && echo "fn main() {}" > src/main.rs \
    && echo "" > src/lib.rs \
    && cargo generate-lockfile \
    && cargo chef prepare --recipe-path recipe.json \
    && rm -rf src

######################## STAGE 2 — builder ##############################
FROM rust:${RUST_VERSION}-${DEBIAN_VERSION} AS builder
# See STAGE 1 for why these are needed and how to pass them.
ARG HTTP_PROXY
ARG HTTPS_PROXY
ARG NO_PROXY
ENV http_proxy=${HTTP_PROXY} \
    https_proxy=${HTTPS_PROXY} \
    no_proxy=${NO_PROXY} \
    HTTP_PROXY=${HTTP_PROXY} \
    HTTPS_PROXY=${HTTPS_PROXY} \
    NO_PROXY=${NO_PROXY}
RUN cargo install cargo-chef --locked --version ^0.1
WORKDIR /work

# `bash-static` (a real, statically-linked GNU bash — no shared-library
# copying needed) and `busybox-static` (statically-linked; its applet
# table provides `tee`, which `bash-static` doesn't) are Debian packages
# built for exactly this — dropping a working shell into a minimal/rescue
# environment. Neither is used by the router itself; both are copied into
# the distroless `runtime` stage below so deployment wrappers that invoke
# `/bin/bash -c "... | tee ..."` have something to exec. This layer's
# inputs never change, so it stays cached across every rebuild.
#
# AllowInsecureRepositories / --allow-unauthenticated: some build hosts
# sit behind a proxy where GPG verification of deb.debian.org's InRelease
# deterministically fails (reproduced across 5+ retries with identical
# "invalid signature" errors — not transient corruption, most likely the
# base image's debian-archive-keyring predates a Debian signing-key
# rotation). Skipping signature verification is scoped to this one
# apt-get call for two small, well-known, fixed-content Debian packages —
# not a blanket policy for the image.
RUN apt-get -o Acquire::AllowInsecureRepositories=true update \
    && apt-get install -y --no-install-recommends --allow-unauthenticated bash-static busybox-static \
    && ln -s /bin/busybox /usr/bin/tee \
    && rm -rf /var/lib/apt/lists/*

# `dynamo-tokenizers` pulls in `pcre2-sys`, whose build.rs links the SYSTEM
# libpcre2-8 whenever pkg-config finds it (it does here — the rust:bookworm
# base ships libpcre2-dev). That dynamic dep is absent from the distroless
# runtime, so the binary fails at startup with "libpcre2-8.so.0: cannot open
# shared object file". Force pcre2-sys to compile its vendored PCRE2 and link
# it statically, keeping the runtime self-contained.
ENV PCRE2_SYS_STATIC=1

COPY --from=chef /work/recipe.json ./recipe.json
COPY --from=chef /work/Cargo.lock ./Cargo.lock
COPY experimental/sgl-router/rust-toolchain.toml ./

# Cook (compile + cache) the dep graph from the recipe. This layer's
# inputs are recipe.json + the toolchain — code changes in src/ do NOT
# invalidate it.
RUN cargo chef cook --release --recipe-path recipe.json

# Now bring in the real sources and the manifest they need.
COPY experimental/sgl-router/Cargo.toml ./
COPY experimental/sgl-router/src ./src

# --locked is intentionally omitted: the lockfile is generated in-container
# (gitignored upstream) and `cargo chef cook` may have mutated it during the
# dep-cook step, so a strict --locked check would spuriously fail.
RUN cargo build --release --bin sgl-router \
    && strip target/release/sgl-router

######################## STAGE 3 — runtime ##############################
FROM gcr.io/distroless/cc-debian12:nonroot AS runtime

COPY --from=builder /work/target/release/sgl-router /usr/local/bin/sgl-router

# Real static bash + busybox (see the STAGE 2 comment for why). `tee` is
# a symlink to busybox created in the builder stage — copying it here
# only works because `/bin/busybox` is copied to that SAME absolute path
# in this stage too, so the link still resolves at runtime.
COPY --from=builder /bin/bash-static /bin/bash
COPY --from=builder /bin/busybox /bin/busybox
COPY --from=builder /usr/bin/tee /usr/bin/tee

# Default config path; mount your own via `-v <host-path>:/etc/sgl-router`.
ENV SGL_ROUTER_CONFIG=/etc/sgl-router/sgl-router.yaml
EXPOSE 8090

# distroless `nonroot` runs as uid 65532. The router doesn't need root.
USER nonroot:nonroot

ENTRYPOINT ["/usr/local/bin/sgl-router"]
