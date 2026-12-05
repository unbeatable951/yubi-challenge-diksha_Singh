IMAGE := yubival:1.0.0
PY ?= python3
export OPENBLAS_NUM_THREADS = 1
export PYTHONPATH = src

.PHONY: run local test serve sample fit docker-test

run:            ## build the image and run the full evaluation (outputs in ./out)
	docker build -t $(IMAGE) .
	mkdir -p out
	docker run --rm --user $$(id -u):$$(id -g) -v "$(CURDIR)/out:/app/out" $(IMAGE)

docker-test:    ## run the test suite inside the image
	docker build -t $(IMAGE) .
	docker run --rm $(IMAGE) python -m pytest -q -p no:cacheprovider

local:          ## same evaluation without Docker
	$(PY) -m yubival run --out out

test:
	$(PY) -m pytest -q

serve:          ## analyst UI on http://localhost:8000
	$(PY) -m yubival serve

sample:         ## export the synthetic market as CSV
	$(PY) -m yubival export --out data/sample

fit:            ## re-estimate noise parameters from a deliberately wrong start
	$(PY) -m yubival fit --perturb 2.5
