.DEFAULT_GOAL := help
.DELETE_ON_ERROR:

UV ?= uv
NUMBA_THREADS ?= 4

export OPENBLAS_NUM_THREADS := 1
export VECLIB_MAXIMUM_THREADS := 1
export OMP_NUM_THREADS := 1
export NUMBA_NUM_THREADS := $(NUMBA_THREADS)
export MPLBACKEND := Agg
export MPLCONFIGDIR := $(CURDIR)/.cache/matplotlib
export NUMBA_CACHE_DIR := $(CURDIR)/.cache/numba

SRC := src/patterned_edges
CALC := $(SRC)/calculations
CORE := $(SRC)/cli.py $(SRC)/paths.py
SOLVER := uv.lock
NEUTRAL := $(SRC)/response.py $(SOLVER)
DIRAC := $(SRC)/dirac_termination.py $(SRC)/edge_estimates.py $(SRC)/response.py
CHARGED_TRANSPORT := $(addprefix $(CALC)/,charged_equilibrium.py charged_transport.py)
WALL_FIT := $(addprefix $(CALC)/,neutral_channel.py strip_matrix.py)
STEMS := clean_response freezeout walls response slip dirac_edges wall-axion-drag resolved
FIG_TARGETS := $(addprefix fig-,$(subst _,-,$(STEMS)))
DATA_TARGETS := $(addprefix data-,$(subst _,-,$(STEMS)))
FIGURE_DATA := $(addprefix data/figures/,$(addsuffix .npz,$(STEMS)))
PDFS := $(addprefix figures/,$(addsuffix .pdf,$(STEMS)))
ENV := .venv/.paper-ready
PAPER := $(UV) run --no-sync patterned-edges

.PHONY: help sync all figures data tables quoted-numbers $(FIG_TARGETS) $(DATA_TARGETS)

help:
	@printf '%s\n' 'make figures        Build all eight figure PDFs and their data' \
		'make data           Build figure arrays, supplement tables, and quoted numbers' \
		'make all            Build all data and PDFs' \
		'make tables         Build the six supplemental table datasets' \
		'make quoted-numbers Write the numerical checks quoted in the paper' \
		'make sync           Set up the locked Python environment' \
		'Figure targets' '  $(FIG_TARGETS)' \
		'Data-only targets' '  $(DATA_TARGETS)'

all: data figures
figures: $(PDFS)
data: $(FIGURE_DATA) tables quoted-numbers
tables: data/supplement-tables.json
quoted-numbers: data/quoted-numbers.txt
sync: $(ENV)

$(ENV): Makefile pyproject.toml .python-version $(SOLVER)
	$(UV) sync --locked
	@touch $@

define figure_targets
fig-$(subst _,-,$(1)): figures/$(1).pdf
data-$(subst _,-,$(1)): data/figures/$(1).npz
endef
$(foreach stem,$(STEMS),$(eval $(call figure_targets,$(stem))))

.SECONDEXPANSION:
figures/%.pdf: data/figures/%.npz scripts/$$(subst -,_,$$*).py scripts/style.py scripts/revtex.py | $(ENV)
	$(UV) run --no-sync python scripts/$(subst -,_,$*).py

data/figures/%.npz: $(CORE) $(SRC)/plot_data.py $(SRC)/ripple_inverse.py $(NEUTRAL) $(DIRAC) | $(ENV)
	$(PAPER) figure-data $*

data/figures/clean_response.npz: data/neutral-spectrum.npz data/freezeout_neutral.json
data/figures/freezeout.npz: data/neutral-spectrum.npz data/freezeout_neutral.json
data/figures/walls.npz: data/neutral-spectrum.npz data/wall-sweeps.json data/strong_walls.json
data/figures/response.npz data/figures/slip.npz: data/neutral-spectrum.npz
data/figures/wall-axion-drag.npz: data/wall_axion_drag.json
data/figures/resolved.npz: data/planar_response.json data/strip_wall_matrix.json data/fixed_density_crossing.json

data/neutral-spectrum.npz: $(CORE) $(NEUTRAL) | $(ENV)
	$(PAPER) calculate neutral-spectrum

data/freezeout_neutral.json: data/neutral-spectrum.npz $(CORE) $(CALC)/freezeout.py $(WALL_FIT) $(SOLVER) | $(ENV)
	$(PAPER) calculate mirror-freezeout

data/wall_axion_drag.json: data/freezeout_neutral.json $(CORE) $(CALC)/axion_freezeout.py $(WALL_FIT) $(SOLVER) | $(ENV)
	$(PAPER) calculate wall-axion

data/strong_walls.json: $(CORE) $(CALC)/mechanical_slip.py | $(ENV)
	$(PAPER) calculate classical-walls

data/incoherent_modulus.json: $(CORE) $(addprefix $(CALC)/,incoherent_modulus.py neutral_weyl_regular.py neutral_weyl_nonlinear.py) $(SOLVER) | $(ENV)
	$(PAPER) calculate incoherent-modulus

data/wall-sweeps.json: data/neutral-spectrum.npz data/strong_walls.json data/incoherent_modulus.json $(CORE) $(CALC)/wall_sweeps.py $(WALL_FIT) $(SOLVER) | $(ENV)
	$(PAPER) calculate wall-sweeps

data/planar_response.json: $(CORE) $(CALC)/charged_spectrum.py $(SOLVER) | $(ENV)
	$(PAPER) calculate charged-spectrum

data/spectrum_mu0p01.json: $(CORE) $(CALC)/charged_spectrum.py $(SOLVER) | $(ENV)
	$(PAPER) calculate near-neutral-spectrum

data/fixed_density_crossing.json: $(CORE) $(CALC)/fixed_density.py $(CHARGED_TRANSPORT) $(SOLVER) | $(ENV)
	$(PAPER) calculate fixed-density

data/strip_wall_matrix.json: data/fixed_density_crossing.json data/planar_response.json $(CORE) $(CALC)/strip_matrix.py $(CHARGED_TRANSPORT) $(SOLVER) | $(ENV)
	$(PAPER) calculate charged-wall-matrix

data/supplement-tables.json: data/neutral-spectrum.npz data/wall-sweeps.json data/fixed_density_crossing.json $(CORE) $(SRC)/tables.py $(DIRAC) | $(ENV)
	$(PAPER) calculate tables

data/quoted-numbers.txt: data/neutral-spectrum.npz data/wall-sweeps.json data/fixed_density_crossing.json data/spectrum_mu0p01.json data/incoherent_modulus.json $(CORE) $(SRC)/quoted_numbers.py $(DIRAC) | $(ENV)
	$(PAPER) calculate quoted-numbers
