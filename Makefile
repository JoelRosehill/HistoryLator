PY ?= python3
export PYTHONPATH := src

.PHONY: start phone help doctor all capture restore layout htr adjudicate review ingest \
        compose translate evaluate serve compare-vision test clean-derived \
        fetch-models

# The only command most people need.
start:
	@./start

# Kept because it was documented; ./start does this now.
phone:
	@./start

help:
	@echo "./start        set up if needed, then open the website. Start here."
	@echo "               phones on this network can scan pages straight in"
	@echo "./start --local  keep everything on this computer"
	@echo "make doctor    check this machine: is the hardware enough, are the models here"
	@echo "make fetch-models  download the model weights (16 MB, once)"
	@echo "make all       capture -> restore -> layout -> htr -> adjudicate -> review"
	@echo "make capture   stage 0: check photographs BEFORE you pack the book away"
	@echo "make restore   stage 1: clean camera originals into data/01_normalized"
	@echo "make layout    stage 2: segment restored pages into line crops"
	@echo "make htr       stage 3: transcribe line crops with each engine"
	@echo "make adjudicate stage 4: decide what each line says"
	@echo "make review    stage 5: build the offline review file to send out"
	@echo "make ingest FILE=review-p0054.json   apply the reviewer's answers"
	@echo "make compose   stage 7: verified lines -> paragraphs"
	@echo "make translate stage 8: German -> raw Latvian"
	@echo "make evaluate  CER/WER against held-out pages only"
	@echo "make compare-vision  score the served vision model against the hand"
	@echo "make test      run the test suite"
	@echo "make clean-derived  delete every derived stage, keeping data/00_raw"

all: restore layout htr adjudicate review

doctor:
	$(PY) -m historylator.cli doctor

fetch-models:
	$(PY) -m historylator.cli fetch-models

capture:
	$(PY) -m historylator.cli capture

restore:
	$(PY) -m historylator.cli restore

layout:
	$(PY) -m historylator.cli layout

htr:
	$(PY) -m historylator.cli htr

adjudicate:
	$(PY) -m historylator.cli adjudicate

review:
	$(PY) -m historylator.cli review

ingest:
	@test -n "$(FILE)" || (echo "usage: make ingest FILE=review-p0054.json" && exit 1)
	$(PY) -m historylator.cli ingest "$(FILE)"

compose:
	$(PY) -m historylator.cli compose

translate:
	$(PY) -m historylator.cli translate

evaluate:
	$(PY) -m historylator.cli evaluate

compare-vision:
	$(PY) -m historylator.cli compare-vision $(ARGS)

# HOST=0.0.0.0 makes it reachable from the rest of your network. There is no
# password on it, so only do that on a network you trust.
serve:
	$(PY) -m historylator.cli serve --host $(or $(HOST),127.0.0.1) --port $(or $(PORT),8765)

test:
	$(PY) -m pytest -q

# Never touches data/00_raw. Those are the only irreplaceable files here.
clean-derived:
	rm -rf data/01_normalized/* data/02_layout/* data/03_htr/* \
	       data/04_consensus/* data/06_reading/* data/07_translation/*
	@echo "derived stages cleared; data/00_raw and data/05_verified untouched"
