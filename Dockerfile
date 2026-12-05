# syntax=docker/dockerfile:1

# Release build of ferrous-agent (static musl). First cold compile of rig-core /
# arrow / parquet can take 10–20+ minutes; BuildKit cargo caches and a dependency
# pre-build layer keep subsequent `docker compose up --build` runs from redoing
# that work when only src/skills change.

FROM rust:1.98-alpine AS builder

# hadolint ignore=DL3018
RUN apk add --no-cache musl-dev ca-certificates binutils \
    && rustup target add x86_64-unknown-linux-musl \
    && printf 'nonroot:x:10001:10001:nonroot:/:/sbin/nologin\n' > /etc/passwd.scratch \
    && printf 'nonroot:x:10001:\n' > /etc/group.scratch \
    && mkdir -p /tmp_scratch /delta_scratch \
    && chmod 1777 /tmp_scratch \
    && chown 10001:10001 /delta_scratch

WORKDIR /build

ENV CARGO_TERM_COLOR=always \
    CARGO_REGISTRIES_CRATES_IO_PROTOCOL=sparse \
    RUSTFLAGS="-C target-feature=+crt-static"

# 1) Dependency layer — invalidated only when manifests change.
COPY Cargo.toml Cargo.lock ./
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/usr/local/cargo/git \
    --mount=type=cache,target=/build/target \
    mkdir -p src \
    && printf 'pub fn _docker_dep_stub() {}\n' > src/lib.rs \
    && printf 'fn main() {}\n' > src/main.rs \
    && cargo build --release --locked --target x86_64-unknown-linux-musl --bin ferrous-agent \
    && rm -rf src

# 2) Application sources (skills are include_str!'d at compile time).
COPY src ./src
COPY skills ./skills

# Copy the binary out of the cache mount so the scratch stage can use it.
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/usr/local/cargo/git \
    --mount=type=cache,target=/build/target \
    touch src/lib.rs src/main.rs \
    && cargo build --release --locked --target x86_64-unknown-linux-musl --bin ferrous-agent \
    && cp target/x86_64-unknown-linux-musl/release/ferrous-agent /tmp/ferrous-agent \
    && strip /tmp/ferrous-agent

FROM scratch

COPY --from=builder /etc/passwd.scratch /etc/passwd
COPY --from=builder /etc/group.scratch /etc/group
COPY --from=builder /etc/ssl/certs/ca-certificates.crt /etc/ssl/certs/ca-certificates.crt
COPY --from=builder --chown=10001:10001 /tmp_scratch /tmp
COPY --from=builder --chown=10001:10001 /delta_scratch /delta
COPY --from=builder /tmp/ferrous-agent /ferrous-agent

USER 10001:10001

EXPOSE 8081

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD ["/ferrous-agent", "--healthcheck"]

ENTRYPOINT ["/ferrous-agent"]
CMD ["serve"]
