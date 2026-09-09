PY ?= python3
export PYTHONPATH := src

.PHONY: help restore layout review test clean-derived

help:
	@echo "make restore   stage 1: clean camera originals into data/01_normalized"
	@echo "make layout    stage 2: segment restored pages into line crops"
	@echo "make review    stage 5: build the offline review file to send out"
	@echo "make test      run the test suite"
	@echo "make clean-derived  delete every derived stage, keeping data/00_raw"

restore:
	$(PY) -m historylator.cli restore

layout:
	$(PY) -m historylator.cli layout

review:
	$(PY) -m historylator.cli review

test:
	$(PY) -m pytest -q

# Never touches data/00_raw. Those are the only irreplaceable files here.
clean-derived:
	rm -rf data/01_normalized/* data/02_layout/* data/03_htr/* \
	       data/04_consensus/* data/06_reading/* data/07_translation/*
	@echo "derived stages cleared; data/00_raw and data/05_verified untouched"
