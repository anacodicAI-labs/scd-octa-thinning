.PHONY: all index features train evaluate ab_test external longitudinal templates device graders \
        cohort2_index cohort2_features cohort2_ab_test clean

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

# train on one cohort, test on another, e.g.
#   make external EXT_TRAIN=$(C2_RESULTS)/features.csv EXT_TEST=$(RESULTS)/features.csv
# Both tables must come from the same feature code and settings, or the test
# measures the preprocessing difference rather than the cohort difference.
EXT_TRAIN ?= $(C2_RESULTS)/features.csv
EXT_TEST  ?= $(RESULTS)/features.csv
external:
	$(RUN) scd_oct.evaluate external --train-features $(EXT_TRAIN) --test-features $(EXT_TEST) --out-dir $(RESULTS)/external

ab_test:
	$(RUN) scd_oct.ab_test --features $(RESULTS)/features.csv --out-dir $(RESULTS)/ab_test --repeats 30 --null-repeats 20

longitudinal:
	$(RUN) scd_oct.longitudinal --features $(RESULTS)/features.csv --out-dir $(RESULTS)/longitudinal

# ---------------------------------------------------------------------------
# Second cohort: cropped B-scan exports, one file per patient and position,
# named <patient>-<1..4>, with a wide label sheet. Axial-only features.
# ---------------------------------------------------------------------------
C2_ROOT    ?= ./data/cohort2/images
C2_LABELS  ?= ./data/cohort2/labels.xlsx
C2_RESULTS ?= $(RESULTS)/cohort2

cohort2_index:
	$(RUN) scd_oct.cohort_index --root "$(C2_ROOT)" --labels "$(C2_LABELS)" --out $(C2_RESULTS)/index.csv

cohort2_features:
	$(RUN) scd_oct.cropped_bscan --index $(C2_RESULTS)/index.csv --out $(C2_RESULTS)/features.csv --qc-dir $(C2_RESULTS)/qc

cohort2_ab_test:
	$(RUN) scd_oct.ab_test --features $(C2_RESULTS)/features.csv --out-dir $(C2_RESULTS)/ab_test --repeats 30 --null-repeats 20

templates:
	$(RUN) scd_oct.agreement templates --index $(RESULTS)/index.csv --out-dir ./data/templates

device:
	$(RUN) scd_oct.agreement device --features $(RESULTS)/features.csv --device-csv $(DEVICE_CSV) --out-dir $(RESULTS)/agreement

graders:
	$(RUN) scd_oct.agreement graders --predictions $(RESULTS)/models/oof_predictions.csv --graders-csv $(GRADERS_CSV) --out-dir $(RESULTS)/agreement

clean:
	rm -rf $(RESULTS)
