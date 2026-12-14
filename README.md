# Bayesian Optimization for CO Electrolysis Conditions

A two-stage Python tool that helps choose the next experiment for CO-to-acetate electrolysis when data are scarce. Built with AI coding tools for the course *AI for Experimental Chemistry* (Washington University in St. Louis, Fall 2026).

**Authors:** Haocheng Xu and Siyang Xing (Ph.D. candidate, Washington University in St. Louis)

| Stage | Notebook | Open in Colab |
|---|---|---|
| 1. Selectivity score by active preference learning | `stage1_preference_learning/Electrochemical_Preference_Learning.ipynb` | [Open](https://colab.research.google.com/github/YOUR-USERNAME/electrolysis-bayesian-optimization/blob/main/stage1_preference_learning/Electrochemical_Preference_Learning.ipynb) |
| 2. Condition optimization (Bayesian optimization) | `stage2_condition_bo/Stage2_Condition_BO.ipynb` | [Open](https://colab.research.google.com/github/YOUR-USERNAME/electrolysis-bayesian-optimization/blob/main/stage2_condition_bo/Stage2_Condition_BO.ipynb) |

> Replace `YOUR-USERNAME` with your GitHub username after uploading.

## The problem

- **Inputs (cell conditions):** membrane type, KOH concentration, temperature.
- **Outputs:** acetate and H₂ Faradaic efficiency (FE) at 100, 200, 300 and 400 mA/cm², and stability at 200 mA/cm².
- **Data:** 13 selectivity conditions and 6 stability tests from published source data, which is far too few for a black-box model.

## Stage 1: turning FE curves into one selectivity score

A fixed weighted sum cannot express how a researcher actually ranks results. Preferences are threshold-like: one excellent current density beats four mediocre ones, but once one is excellent, more excellent ones matter most. PCA does not know that higher acetate is better.

- A continuous 0–2 progress score per current density for acetate (higher is better) and H₂ (lower is better), taking the worse of the two.
- **Active preference learning:** the tool shows pairs of curves, the user picks the better one, and a Bradley–Terry pairwise model with non-negative coefficients learns the tie-breaking preference. This guarantees that higher acetate or lower H₂ can never lower the score.
- The tool only asks about pairs that the rules cannot already decide, and prioritizes the most uncertain ones.

## Stage 2: recommending the next conditions

- **Lifetime definition:** time until acetate FE first drops below 80% of its running maximum. Tests that end before failing are flagged as *censored*.
- **Surrogate models:** a Gaussian process for selectivity (captures temperature × KOH interactions), and a Bayesian additive model for lifetime (lets one membrane's temperature trend inform another).
- **Acquisition:** Monte Carlo expected improvement on a user-weighted objective, `u = w·S/100 + (1−w)·log(1+T)/log(1+1000 h)`. Recommends 3 diverse conditions, and prefers completing half-measured conditions.
- **Validation:** leave-one-out cross-validation, plus an external validation mode that never trains on the uploaded data.

**Honest result:** with 13 + 6 data points, predictive power is weak (see the leave-one-out table in `docs/design_notes_zh.md`). The tool's value is choosing which missing data to collect next, not claiming to have found a better condition.

## Repository layout

```
stage1_preference_learning/   Notebook, preference model, UI, tests, input template
stage2_condition_bo/          Notebook, BO code, UI, tests, stability data
data/                         Curated source-data tables and the mapping to the paper's figures
docs/design_notes_zh.md       Full design discussion (in Chinese)
```

## Run it

- **Colab (easiest):** use the links above, then *Run all*. Both notebooks contain the data and code they need. The interactive interface text is in Chinese; code, comments and docstrings are in English.
- **Locally:** `pip install -r stage1_preference_learning/requirements.txt`, then open the notebooks in Jupyter. Tests: `python test_preference.py` and `python test_condition_bo.py`.

## Data source

All values come from the Source Data file of Deng et al., *Diaphragm-based carbon monoxide electrolyzers for multicarbon production under alkaline conditions*, **Nature Communications** 16, 8444 (2025), https://doi.org/10.1038/s41467-025-63004-1. Some experimental conditions were inferred from figure captions; these are listed in `docs/design_notes_zh.md`. No values were interpolated or invented.
