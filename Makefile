# Reproduction targets. See README.md (levels L0-L3) and AGENTS.md.
#   make verify       L0: check every claim of the paper against the stored scores (seconds, numpy/pandas/scipy/pyyaml)
#   make paper        build paper/main.pdf and paper/supplement.pdf (pdflatex + bibtex; tools/build_pdfs.sh)
#   make arxiv        build arxiv/ (the arXiv upload: main text in reading layout + supplement), arxiv.tar.gz and arxiv_preview.pdf
#   make check-refs   L0: check the figure, table and section numbers cited in the documentation and the paths it names
#   make checksums    L0: verify the SHA-256 checksums of the data and stored results in the repository
#   make tables       L1: regenerate the tables that need only stored scores, and show any difference from the committed ones
#   make tables-large L1: regenerate the tables that need per-location predictions (bootstrap, diagnostics)
#   make figures      L1: regenerate the figures from the stored scores
#   make figures-large L1: regenerate the figures that need per-location predictions (maps, distance, calibration)
#   make best         L1: rebuild results_best (blind) and results_bestof (sensitivity) from results2 + results_tuned
#   make checksums-update   rewrite CHECKSUMS.sha256 after a deliberate change of data or stored results
#   make verify-predictions L1: recompute every stored score from the per-location predictions (needs PRED)
#   make compare-best L1: after make best PRED=<dir>, compare the rebuilt summaries in <dir> with the committed ones
# PRED: directory holding results2/, results_tuned/ and results_best/ WITH the large per-location caches (MODIS, KAUST),
#       e.g. the repository with the downloads of release v1.0 unpacked.
PYTHON ?= python3
PRED ?= .

.PHONY: arxiv verify check-refs paper verify-predictions checksums checksums-update tables tables-large figures figures-large best diff compare-best all

verify:
	$(PYTHON) verify_claims.py

verify-predictions:
	$(PYTHON) verify_claims.py --predictions $(PRED)

checksums:
	sha256sum -c --quiet CHECKSUMS.sha256 && echo "CHECKSUMS.sha256: all files OK"

checksums-update:
	bash tools/make_checksums.sh

# Tables from stored scores only (metrics.csv, uq_metrics.csv): KAUST, coverage figure,
# tuning figure, methods.
tables:
	cd paper && $(PYTHON) make_tables.py ../results_best
	cd paper && $(PYTHON) make_methods_table.py
	@$(MAKE) --no-print-directory diff

# Tables that need the per-location predictions (PRED must hold the large caches).
tables-large:
	cd paper && $(PYTHON) make_bootstrap.py $(abspath $(PRED))/results_best
	cd paper && $(PYTHON) make_bootblocks_all.py $(abspath $(PRED))/results_best
	cd paper && $(PYTHON) make_diagnostics.py $(abspath $(PRED))/results_tuned $(abspath $(PRED))/results_best
	cd paper && $(PYTHON) make_initial.py $(abspath $(PRED))
	@$(MAKE) --no-print-directory diff

figures:
	cd paper && $(PYTHON) make_leaderboard_fig.py ../results_best
	cd paper && $(PYTHON) make_rank_figs.py ../results_best
	cd paper && $(PYTHON) make_cerra_fig.py
	cd paper && $(PYTHON) make_data_fig.py
	@$(MAKE) --no-print-directory diff

# Figures that need the per-location predictions (PRED must hold the large caches).
figures-large:
	cd paper && $(PYTHON) make_uq_cost_fig.py $(abspath $(PRED))
	cd paper && $(PYTHON) make_maps.py $(abspath $(PRED))/results_best
	cd paper && $(PYTHON) make_gapdist_fig.py $(abspath $(PRED))/results_best
	@$(MAKE) --no-print-directory diff

# results_best (primary, blind) and results_bestof (better of default and tuned, uses the test set; sensitivity only)
best:
	MODE=blind DEF=$(abspath $(PRED))/results2 TUN=$(abspath $(PRED))/results_tuned OUT=$(abspath $(PRED))/results_best $(PYTHON) make_best.py
	RESULTS=$(PRED)/results_best $(PYTHON) collect.py && RESULTS=$(PRED)/results_best $(PYTHON) uq.py
	MODE=best DEF=$(abspath $(PRED))/results2 TUN=$(abspath $(PRED))/results_tuned OUT=$(abspath $(PRED))/results_bestof $(PYTHON) make_best.py
	RESULTS=$(PRED)/results_bestof $(PYTHON) collect.py && RESULTS=$(PRED)/results_bestof $(PYTHON) uq.py

GEN = paper/tables paper/figs results_best/heaton/by_distance.csv results_best/heatonsim/by_distance.csv results_best/heaton/calibration.csv
diff:
	@git status --porcelain -- $(GEN); test -z "$$(git status --porcelain -- $(GEN))" \
	  && echo "generated tables and figures identical to the committed ones" \
	  || echo "generated files differ from the committed ones, or new ones were written (see git status $(GEN))"

# After `make best PRED=<dir>`: compare the rebuilt summaries in <dir> with the committed ones in this repository.
compare-best:
	@for t in results_best results_bestof; do for f in $$(git ls-files "$$t" | grep -E '/(metrics|uq_metrics)\.csv$$|/choice\.csv$$'); do \
	  cmp -s "$(PRED)/$$f" "$$f" || { echo "differs: $$f"; touch .compare_best_differs; }; done; done; \
	  if [ -e .compare_best_differs ]; then rm -f .compare_best_differs; echo "compare-best: differences found"; exit 1; fi; \
	  echo "compare-best: all identical"

all: checksums verify tables

# Cross-references of the documentation against the compiled numbering (paper/numbering.json) and repository paths.
check-refs:
	$(PYTHON) tools/check_refs.py

paper:
	bash tools/build_pdfs.sh

arxiv:
	bash tools/make_arxiv.sh
