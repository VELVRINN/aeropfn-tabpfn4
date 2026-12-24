PYTHON := OMP_NUM_THREADS=1 .venv/bin/python3
PYTEST := OMP_NUM_THREADS=1 .venv/bin/pytest

.PHONY: audit-secrets figures verify dashboard

audit-secrets:
	@echo "Checking .gitignore patterns & Neural-Fly CSV exclusion..."
	@grep -E "^\.env|data/raw/|results/cache/|exports/\*\.mp4|exports/\*\.wav|\*token\*|\*secret\*|\*api_key\*" .gitignore >/dev/null
	@! find . -maxdepth 4 \( -path "./data" -o -path "./.venv" -o -path "./.git" \) -prune -o -name "*neural*fly*.csv" -print | grep -q .
	@if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then \
		! git ls-files | grep -iE "\.csv$$|(^|/)\.env$$|\.env\.|neural[-_]?fly.*\.(csv|mat|bag|zip)$$" | grep -q .; \
	fi
	@echo "Scanning tracked directories for literal secret patterns..."
	@! grep -rnE --exclude-dir=__pycache__ --exclude-dir=.pytest_cache --exclude-dir=.venv --exclude-dir=data "AIza[0-9A-Za-z_-]{20,}|AQ\.[A-Za-z0-9_-]{20,}|hf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|KGAT_[A-Za-z0-9]{10,}|eyJ[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{10,}|TABPFN_TOKEN\s*=\s*['\"]?[A-Za-z0-9._-]{16,}|HF_TOKEN\s*=\s*['\"]?[A-Za-z0-9._-]{16,}" aeropfn/ src/ colab/ app/ docs/ tests/ results/ .streamlit/ Makefile PROGRESS.md README.md 2>/dev/null
	@echo "OK: zero secrets and zero Neural-Fly CSVs tracked."

figures:
	$(PYTHON) src/make_figures.py

verify: audit-secrets
	@echo "=== Checking Phase 0, Phase 1, & Phase 2 required artifacts ==="
	@test -s results/phase0_t4_probe.json
	@test -s results/data_manifest/real_uav_manifest.json
	@test -s results/eval/phase1_sim_bench.json
	@test -s results/eval/phase1_real_uav.json
	@test -s results/eval/token_ledger.jsonl
	@test -s assets/smoke_track.png
	@test -s assets/smoke_fpv.png
	@test -s assets/clips/hero_rotor_fault.gif
	@test -s assets/figures/fig1_t4_latency_roofline.png
	@test -s assets/figures/fig6_aeropfn_architecture.png
	@test -s app/aeropfn_app.py
	@test -s .streamlit/config.toml
	@echo "=== Running py_compile & pytest (OMP_NUM_THREADS=1, 0 hosted TabPFN-4 tokens) ==="
	$(PYTHON) -m py_compile aeropfn/*.py src/*.py colab/*.py app/*.py tests/*.py
	$(PYTEST) -W error::DeprecationWarning -q tests/

dashboard:
	OMP_NUM_THREADS=1 .venv/bin/streamlit run app/aeropfn_app.py
