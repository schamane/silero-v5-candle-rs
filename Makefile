# Wiederholbare Prüfungen. `make lint-rust` ist der Torwächter, den die
# README-Befehle verwenden.
.PHONY: fmt lint-rust lint-wasm test-wasm check-docs check-linux check-wasm audit test test-debug test-release test-release-cpu test-release-accelerate listen-uk listen-clitics piper-uk check

fmt:
	cargo fmt --all
	cargo fmt --manifest-path wasm/Cargo.toml

lint-rust:
	cargo clippy --locked --workspace --all-targets --features test-util -- -D warnings
	cargo clippy --locked --workspace --all-targets --no-default-features --features test-util -- -D warnings
	cargo clippy --locked --workspace --all-targets --no-default-features --features accelerate,test-util -- -D warnings

# Clippy für den separaten WASM-Workspace, nur wenn das Ziel installiert ist.
lint-wasm:
	@if rustup target list --installed | rg -qx wasm32-unknown-unknown; then \
		cargo clippy --locked --manifest-path wasm/Cargo.toml --target wasm32-unknown-unknown -- -D warnings; \
	else \
		echo "SKIP: Ziel wasm32-unknown-unknown nicht installiert (Installation: rustup target add wasm32-unknown-unknown)"; \
	fi

# Host-Tests des separaten WASM-Workspaces (Sprachbarkeitsfilter, Limit-Cap).
test-wasm:
	cargo test --locked --manifest-path wasm/Cargo.toml

# Lib-Cross-Check gegen Linux, nur wenn das Ziel installiert ist.
check-linux:
	@if rustup target list --installed | rg -qx x86_64-unknown-linux-gnu; then \
		cargo check --lib --locked --target x86_64-unknown-linux-gnu; \
	else \
		echo "SKIP: Ziel x86_64-unknown-linux-gnu nicht installiert"; \
	fi

# Wasm-Workspace-Check, nur wenn das Ziel installiert ist
# (Installation: rustup target add wasm32-unknown-unknown).
check-wasm:
	@if rustup target list --installed | rg -qx wasm32-unknown-unknown; then \
		cargo check --locked --manifest-path wasm/Cargo.toml --target wasm32-unknown-unknown; \
	else \
		echo "SKIP: Ziel wasm32-unknown-unknown nicht installiert (Installation: rustup target add wasm32-unknown-unknown)"; \
	fi

# Supply-Chain-Audit, nur wenn cargo-audit installiert ist
# (Installation: cargo install cargo-audit --locked).
audit:
	@if command -v cargo-audit >/dev/null 2>&1; then \
		cargo audit && cargo audit --file wasm/Cargo.lock; \
	else \
		echo "SKIP: cargo-audit nicht installiert (Installation: cargo install cargo-audit --locked)"; \
	fi

# Goldens brauchen --release (im Debug-Build übersprungen); daher ist das der Standard.
test:
	cargo test --workspace --all-targets --release

# Schneller Debug-Lauf; Golden-Tests werden dabei übersprungen.
test-debug:
	cargo test --workspace --all-targets

test-release:
	cargo test --release --workspace --all-targets

test-release-cpu:
	cargo test --release --workspace --all-targets --no-default-features

test-release-accelerate:
	cargo test --release --workspace --all-targets --no-default-features --features accelerate

# Ukrainischer Hörtest: erzeugt listening/uk/*.wav (nicht im Git).
listen-uk:
	./listening/generate-uk.sh

# Blinder Klitik-Hörtest (mykyta_v2 + Wörterbuch, Standard gegen --skip-clitics).
listen-clitics:
	./listening/clitics-exp.sh

# Weibliche ukrainische Stimme über den nativen Piper-Sidecar; bricht mit
# Download-/Installationshinweis ab, wenn Modell oder piper fehlen.
piper-uk:
	./scripts/piper_uk.sh --out listening/piper-uk.wav -- "Я любл+ю нос+ити в+оду."

check-docs:
	./scripts/check_docs.sh

check: lint-rust lint-wasm check-docs check-linux check-wasm test-wasm audit test-release test-release-cpu test-release-accelerate
