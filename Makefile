.DEFAULT_GOAL := help

export HOST_UID := $(shell id -u)
export HOST_GID := $(shell id -g)

# Local preview of the slides (make slides)
SLIDES_PORT ?= 8000
SLIDES_BIND ?= 127.0.0.1

.PHONY: help build env-check quick bench dgemm pde phi-sweep profile cpu-quick cpu-bench cpu-phi-sweep error-growth fortran-quick fortran-bench cusolver-quick cusolver-bench adi-quick adi-bench analyze slides pdf fonts clean-cache

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

build: ## Build the CUDA 12 / CUDA 13.4 / CPU benchmark images
	docker compose build cuda12 cuda13 cpu

env-check: ## Print GPU / CUDA / cuBLAS / emulation info for each image
	docker compose run --rm -e BENCH_CONDITION=cuda12 cuda12 python src/common.py
	docker compose run --rm -e BENCH_CONDITION=cuda13-emu -e CUBLAS_EMULATE_DOUBLE_PRECISION=1 cuda13 python src/common.py

quick: ## Smoke test with small sizes for all conditions (-> results-quick/)
	QUICK=1 ./run_benchmarks.sh

bench: ## Full run: DGEMM + PDE for all conditions, then report (-> results/)
	./run_benchmarks.sh

dgemm: ## DGEMM only for all conditions
	SKIP_PDE=1 ./run_benchmarks.sh

pde: ## PDE only for all conditions
	SKIP_DGEMM=1 ./run_benchmarks.sh

phi-sweep: ## DGEMM over input exponent ranges phi = 0..4 (-> results-phi/)
	RESULTS_DIR=results-phi SKIP_PDE=1 DGEMM_ARGS="--sizes 2000 4000 8000 --phi 0 0.5 1 2 4" ./run_benchmarks.sh

profile: ## Nsight Systems: which DGEMM kernels run (Ozaki-II / native) (-> results/nsys/)
	./profile_kernels.sh

cpu-quick: ## Smoke test of the C++/Eigen and NumPy CPU baselines (-> results-quick/)
	QUICK=1 ./run_cpu_benchmarks.sh

cpu-bench: ## CPU baselines: C++/Eigen + NumPy, DGEMM + PDE, threads 6/14/16 (-> results/)
	./run_cpu_benchmarks.sh

cpu-phi-sweep: ## CPU DGEMM over phi = 0..4 with the given THREADS (-> results-phi/)
	RESULTS_DIR=results-phi SKIP_PDE=1 THREADS="$${THREADS:-6}" DGEMM_ARGS="--sizes 2000 4000 8000 --phi 0 0.5 1 2 4" ./run_cpu_benchmarks.sh

error-growth: ## Reproduce the FP64 DGEMM error by imitating the summation order (-> results-phi/error_growth.json)
	docker compose run --rm -T -e BENCH_CONDITION=error-growth cpu python src/check_error_growth.py

fortran-quick: ## Smoke test of the Fortran drop-in (OpenBLAS vs NVBLAS native/emu) (-> results-quick/fortran/)
	QUICK=1 ./run_fortran_benchmarks.sh

fortran-bench: ## Fortran drop-in: same binary on OpenBLAS / NVBLAS (LD_PRELOAD) native / emu (-> results-fortran/)
	./run_fortran_benchmarks.sh

cusolver-quick: ## Smoke test of the cuSOLVER math-mode / cuBLAS level-3 experiment (-> results-quick/cusolver/)
	QUICK=1 ./run_cusolver_benchmarks.sh

cusolver-bench: ## cuSOLVER LU / Cholesky / QR / eigh with FP64 emulation, cuBLAS level-3, nsys (-> results-cusolver/)
	./run_cusolver_benchmarks.sh

adi-quick: ## Smoke test of the ADI solver comparison (-> results-quick/adi/)
	QUICK=1 ./run_adi_benchmarks.sh

adi-bench: ## ADI step with dense propagator / dense LU / tridiagonal solvers, emulation off and on (-> results-adi/)
	./run_adi_benchmarks.sh

analyze: ## Regenerate figures and report.md from results/ and results-phi/
	docker compose run --rm -T -e BENCH_CONDITION=analysis cuda13 python src/analyze_results.py --results-dir results
	@if [ -d results-phi ]; then docker compose run --rm -T -e BENCH_CONDITION=analysis cuda13 python src/analyze_results.py --results-dir results-phi; fi

slides: ## Serve slides-jp/ at http://localhost:8000 with browser caching off (SLIDES_PORT / SLIDES_BIND to change)
	@python3 scripts/serve-slides.py --directory slides-jp --port $(SLIDES_PORT) --bind $(SLIDES_BIND)

pdf: ## Export the slides to slides-jp/slides-jp.pdf with decktape (DECKTAPE_ARGS to change its options)
	$(MAKE) -C slides-jp slides-jp

fonts: ## Subset the vendored slide fonts to the characters used in slides-jp/index.html
	scripts/subset-fonts.sh

clean-cache: ## Remove cached NumPy reference solutions
	rm -rf cache
