FROM harbor.local.clusters/bp/lmsysorg/sglang:sgl-router-online-0905 AS builder

WORKDIR /opt/sgl-router

COPY . .

ENV RUSTUP_TOOLCHAIN=1.97.1

RUN rustup toolchain install 1.97.1 \
      --profile minimal \
      --component rustfmt \
    && rustc --version \
    && cargo --version \
    && cargo fmt --all -- --check \
    && cargo test --lib --locked \
    && cargo test --test proxy --locked \
    && cargo build --release --locked --bin sgl-router

FROM harbor.local.clusters/bp/lmsysorg/sglang:sgl-router-online-0905

COPY --from=builder \
    /opt/sgl-router/target/release/sgl-router \
    /usr/local/bin/sgl-router-pd

RUN chmod +x /usr/local/bin/sgl-router-pd

ENTRYPOINT ["/usr/local/bin/sgl-router-pd"]
