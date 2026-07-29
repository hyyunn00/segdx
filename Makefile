.PHONY: check-vendor test

# Compares the vendored vendor/metrics.py against the current upstream file
# in the sibling Chulab-Signal_Segmentation repo. Mismatches only warn --
# upgrading vendor/metrics.py is a conscious decision (see its header),
# not something this target should force.
check-vendor:
	@upstream=../Chulab-Signal_Segmentation/utils/metrics.py; \
	if [ ! -f "$$upstream" ]; then \
		echo "WARNING: upstream file not found at $$upstream, skipping check"; \
		exit 0; \
	fi; \
	recorded="74d39afa85b65a2a353e2be31a83dcd34db54947750d8b36e3884901a6722598"; \
	current=$$(shasum -a 256 "$$upstream" | cut -d' ' -f1); \
	if [ "$$recorded" != "$$current" ]; then \
		echo "WARNING: vendor/metrics.py is stale."; \
		echo "  recorded sha256: $$recorded"; \
		echo "  upstream sha256: $$current"; \
		echo "  Re-copy vendor/metrics.py, update its header and this Makefile,"; \
		echo "  and re-validate against a freshly regenerated golden file."; \
	else \
		echo "vendor/metrics.py matches upstream ($$current)"; \
	fi

test:
	pytest
