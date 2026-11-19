.PHONY: all index features train evaluate ab_test external longitudinal templates device graders clean

ifndef PYTHON
  ifneq ($(wildcard $(CURDIR)/.venv/bin/python),)
    PYTHON := $(CURDIR)/.venv/bin/python
  else
    PYTHON := python3
  endif
endif

RUN        = PYTHONPATH=./src $(PYTHON) -m
DATA_ROOT ?= ./data/raw/images
LABELS    ?= ./data/raw/labels.xlsx
RESULTS   ?= ./results
# filled in by the clinical team (see `make templates`)
DEVICE_CSV  ?= ./data/device_thickness.csv
GRADERS_CSV ?= ./data/grader_labels.csv

all: index features train evaluate longitudinal

index:
	$(RUN) scd_oct.inventory --data-root "$(DATA_ROOT)" --labels-xlsx "$(LABELS)" --out $(RESULTS)/index.csv

features:
	$(RUN) scd_oct.features --index $(RESULTS)/index.csv --out $(RESULTS)/features.csv --qc-dir $(RESULTS)/qc

train:
	$(RUN) scd_oct.train --features $(RESULTS)/features.csv --out-dir $(RESULTS)/models

evaluate:
	$(RUN) scd_oct.evaluate internal --features $(RESULTS)/features.csv --out-dir $(RESULTS)/evaluate --split-json $(RESULTS)/splits/patient_split.json

# train on one cohort, test on another: make external EXT_TRAIN=boston/features.csv EXT_TEST=results/features.csv
EXT_TRAIN ?= ./external/boston/features.csv
EXT_TEST  ?= $(RESULTS)/features.csv
external:
	$(RUN) scd_oct.evaluate external --train-features $(EXT_TRAIN) --test-features $(EXT_TEST) --out-dir $(RESULTS)/external

ab_test:
	$(RUN) scd_oct.ab_test --features $(RESULTS)/features.csv --out-dir $(RESULTS)/ab_test --repeats 30 --null-repeats 20

longitudinal:
	$(RUN) scd_oct.longitudinal --features $(RESULTS)/features.csv --out-dir $(RESULTS)/longitudinal

templates:
	$(RUN) scd_oct.agreement templates --index $(RESULTS)/index.csv --out-dir ./data/templates

device:
	$(RUN) scd_oct.agreement device --features $(RESULTS)/features.csv --device-csv $(DEVICE_CSV) --out-dir $(RESULTS)/agreement

graders:
	$(RUN) scd_oct.agreement graders --predictions $(RESULTS)/models/oof_predictions.csv --graders-csv $(GRADERS_CSV) --out-dir $(RESULTS)/agreement

clean:
	rm -rf $(RESULTS)
