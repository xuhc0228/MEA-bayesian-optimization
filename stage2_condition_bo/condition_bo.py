"""Stage 2: Bayesian optimization of cell conditions.

Objectives
    S : selectivity score from the stage-1 preference model (0-100, higher is better).
    T : stability time at 200 mA/cm2 in hours (higher is better).

Workflow
    1. Score every FE profile with the stage-1 PreferenceLearner -> S per condition.
    2. Convert each stability time series into one number T (retention time or test length).
    3. Fit one surrogate model per objective on the conditions where it was measured.
       Membrane is categorical; temperature and KOH concentration are continuous.
       Each objective has its own surrogate (defaults: S -> 'gp', T -> 'additive'):
       'additive': y = membrane baseline + f(temperature) + g(KOH), with f and g quadratic and
                   shared by all membranes (Bayesian linear regression, fixed priors).
       'gp':       Gaussian process over all variables; no shared-effect assumption, so it does not
                   carry a trend seen at one temperature/membrane over to others.
    4. Rank conditions on a fine temperature x KOH grid (inside the measured range) by
       Monte-Carlo Expected Improvement of a weighted utility
       u = w * S/100 + (1 - w) * log(1 + T) / log(1 + T_ref), and suggest the top n,
       keeping the suggestions apart from each other.
"""
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from preference import PreferenceLearner, A_COLS, H_COLS

COND_COLS = ['membrane', 'temperature_C', 'KOH_M']
ROOM_TEMPERATURE_C = 23.0


@dataclass
class BOSettings:
    weight_selectivity: float = 0.5   # w; 1 - w goes to stability
    stability_metric: str = 'retention'  # 'retention' or 'max_time'
    retention: float = 0.8            # acetate FE must stay >= retention * running peak
    t_ref_h: float = 1000.0           # stability time mapped to utility 1.0
    xi: float = 0.01                  # EI improvement margin (utility units)
    n_samples: int = 4000             # Monte-Carlo samples for EI
    seed: int = 42
    temperature_step: float = 1.0     # grid resolution for the continuous temperature (C)
    koh_step: float = 0.1             # grid resolution for the continuous KOH concentration (M)
    min_separation: float = 0.25      # suggestions at least this far apart (scaled units; 1 = full range)
    model_selectivity: str = 'gp'       # surrogate for S: 'gp' (no shared-effect assumption) or 'additive'
    model_stability: str = 'additive'   # surrogate for log T: 'additive' (shared T/KOH effects) or 'gp'

    def __post_init__(self):
        if not 0 <= self.weight_selectivity <= 1:
            raise ValueError('weight_selectivity must be in [0, 1].')
        for name in ('model_selectivity', 'model_stability'):
            if getattr(self, name) not in ('additive', 'gp'):
                raise ValueError(f"{name} must be 'additive' or 'gp'.")
        if self.stability_metric not in ('retention', 'max_time'):
            raise ValueError("stability_metric must be 'retention' or 'max_time'.")
        if not 0 < self.retention < 1:
            raise ValueError('retention must be between 0 and 1.')
        if self.t_ref_h <= 0:
            raise ValueError('t_ref_h must be positive.')


# ---------------------------------------------------------------- conditions
def condition_table(sources):
    """Map the 17 stage-1 source blocks to (membrane, temperature_C, KOH_M)."""
    f = sources.copy()
    membrane = f['membrane'].astype(str).str.strip().replace({'Zirfon': 'Zirfon 500+'})
    # Fig. 2b 'PES' has the same FE vector as the Fig. S7 0.22 um PES, so it is the 0.22 um membrane.
    pore = f['pore_size_um'].where(f['pore_size_um'].notna(), 0.22)
    f['membrane'] = np.where(membrane == 'PES', 'PES ' + pore.map('{:g}'.format) + ' um', membrane)
    temperature = f['temperature_C'].astype(float)
    # Fig. 4c was run at 60 C (caption); everything else without a value is room temperature.
    temperature = np.where(temperature.isna() & (f['source_sheet'] == 'Fig. 4c'), 60.0, temperature)
    f['temperature_C'] = np.where(np.isnan(temperature), ROOM_TEMPERATURE_C, temperature)
    f['KOH_M'] = f['KOH_concentration_M'].astype(float).fillna(1.0)
    return f


def candidate_grid(membranes, temperature_range, koh_range, temperature_step=1.0, koh_step=0.1, include=None):
    """Membranes x fine temperature grid x fine KOH grid (continuous variables, discretised finely).

    include: extra conditions (e.g. measured ones) that must be in the grid exactly.
    """
    def axis(lo, hi, step):
        n = int(np.floor((hi - lo) / step + 1e-9))
        return np.round(np.unique(np.r_[lo + step * np.arange(n + 1), hi]), 3)
    t = axis(*temperature_range, temperature_step)
    k = axis(*koh_range, koh_step)
    grid = pd.DataFrame(list(product(sorted(set(membranes)), t, k)), columns=COND_COLS)
    if include is not None:
        grid = pd.concat([grid, include[COND_COLS]], ignore_index=True)
    grid['temperature_C'] = grid['temperature_C'].astype(float).round(3)
    grid['KOH_M'] = grid['KOH_M'].astype(float).round(3)
    return grid.drop_duplicates().reset_index(drop=True)


def _key(frame):
    return list(zip(frame['membrane'], frame['temperature_C'].astype(float), frame['KOH_M'].astype(float)))


# ---------------------------------------------------------------- objective S
def selectivity_scores(sources, learner):
    """Score each FE profile with the stage-1 model; average duplicates of one condition."""
    cols = A_COLS + (H_COLS if learner.has_h else [])
    scored = learner.score(sources[['experiment_id'] + cols])
    scored = sources[['experiment_id'] + COND_COLS].merge(
        scored[['experiment_id', 'preference_score', 'excellent_count', 'qualified_count']], on='experiment_id')
    return (scored.groupby(COND_COLS, as_index=False)
                  .agg(S=('preference_score', 'mean'), n_profiles=('experiment_id', 'count'),
                       profile_ids=('experiment_id', ' | '.join)))


# ---------------------------------------------------------------- objective T
def stability_time(series, metric='retention', retention=0.8):
    """Return (T in hours, censored flag) for one run.

    retention: first time acetate FE drops below retention x running peak (linear interpolation);
               if it never drops, T = last sampled time and the run is right-censored.
    max_time:  last sampled time; always treated as censored (the test was stopped, not failed).
    """
    s = series.sort_values('time_h')
    t = s['time_h'].to_numpy(float)
    a = s['acetate_FE'].to_numpy(float)
    if len(t) == 0:
        raise ValueError('Empty stability series.')
    if metric == 'max_time':
        return float(t[-1]), True
    peak = np.maximum.accumulate(a)
    for i in range(1, len(t)):
        limit = retention * peak[i - 1]
        if a[i] < limit:
            frac = (a[i - 1] - limit) / (a[i - 1] - a[i]) if a[i - 1] > a[i] else 0.0
            return float(t[i - 1] + frac * (t[i] - t[i - 1])), False
    return float(t[-1]), True


def stability_table(runs, series, settings):
    out = []
    for _, run in runs.iterrows():
        T, censored = stability_time(series[series['run_id'] == run['run_id']],
                                     settings.stability_metric, settings.retention)
        out.append({**{c: run[c] for c in COND_COLS}, 'run_id': run['run_id'], 'T_h': T, 'T_censored': censored})
    f = pd.DataFrame(out)
    f['temperature_C'] = f['temperature_C'].astype(float)
    f['KOH_M'] = f['KOH_M'].astype(float)
    # Several runs at one condition: keep the mean time, censored only if all runs were censored.
    return (f.groupby(COND_COLS, as_index=False)
             .agg(T_h=('T_h', 'mean'), T_censored=('T_censored', 'all'), run_ids=('run_id', ' | '.join)))


# ---------------------------------------------------------------- optimizer
class ConditionBO:
    def __init__(self, selectivity, stability, candidates, settings=None):
        self.settings = settings or BOSettings()
        self.candidates = candidates[COND_COLS].drop_duplicates().reset_index(drop=True)
        missing = set(_key(selectivity)) | set(_key(stability))
        missing -= set(_key(self.candidates))
        if missing:
            raise ValueError(f'Measured conditions outside the candidate grid: {sorted(missing)}')
        self.selectivity = selectivity.reset_index(drop=True)
        self.stability = stability.reset_index(drop=True)
        self.membranes = sorted(self.candidates['membrane'].unique())
        self.t_range = (self.candidates['temperature_C'].min(), self.candidates['temperature_C'].max())
        self.k_range = (self.candidates['KOH_M'].min(), self.candidates['KOH_M'].max())

    # Features: one-hot membrane + temperature and KOH scaled to [0, 1].
    # One-hot columns are divided by sqrt(2) so switching membrane is a distance of 1,
    # the same as moving across the full temperature or KOH range.
    def features(self, frame):
        onehot = np.array([[m == name for name in self.membranes] for m in frame['membrane']], float) / np.sqrt(2)
        def scale(x, lo, hi):
            return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)
        t = scale(frame['temperature_C'].to_numpy(float), *self.t_range)
        k = scale(frame['KOH_M'].to_numpy(float), *self.k_range)
        return np.column_stack([onehot, t, k])

    def _fit(self, frame, y, kind):
        """Fit the surrogate chosen for this objective; returns an object with predict(frame) -> (mean, std)."""
        if kind == 'additive':
            return AdditiveModel(self.membranes, self.t_range, self.k_range).fit(frame, y)
        return _GPModel(self._fit_gp(frame, y), self.features)

    def _fit_gp(self, frame, y):
        # Length scale >= 0.3 and noise <= 0.1 keep a GP with very few points from
        # explaining everything as noise (which would make every prediction the mean).
        kernel = (ConstantKernel(1.0, (1e-2, 1e2)) * Matern(1.0, (0.3, 20.0), nu=2.5)
                  + WhiteKernel(1e-2, (1e-6, 0.1)))
        gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=3,
                                      random_state=self.settings.seed)
        gp.fit(self.features(frame), y)
        return gp

    def utility(self, S, T):
        w, ref = self.settings.weight_selectivity, self.settings.t_ref_h
        s = np.clip(np.asarray(S, float) / 100.0, 0, 1)
        t = np.clip(np.log1p(np.maximum(np.asarray(T, float), 0)) / np.log1p(ref), 0, 1)
        return w * s + (1 - w) * t

    def predict(self):
        """Predicted S and T for every candidate; measured values are used where available."""
        c = self.candidates.copy()
        gp_s = self._fit(self.selectivity, self.selectivity['S'].to_numpy(float), self.settings.model_selectivity)
        gp_t = self._fit(self.stability, np.log1p(self.stability['T_h'].to_numpy(float)), self.settings.model_stability)
        c['S_mean'], c['S_std'] = gp_s.predict(c)
        c['S_mean'] = c['S_mean'].clip(0, 100)  # S is a 0-100 score
        logt, logt_sd = gp_t.predict(c)
        c['logT_mean'], c['logT_std'] = logt, logt_sd
        measured_s = dict(zip(_key(self.selectivity), self.selectivity['S']))
        measured_t = dict(zip(_key(self.stability), self.stability['T_h']))
        keys = _key(c)
        c['S_measured'] = [measured_s.get(k, np.nan) for k in keys]
        c['T_measured_h'] = [measured_t.get(k, np.nan) for k in keys]
        has_s, has_t = c['S_measured'].notna(), c['T_measured_h'].notna()
        c.loc[has_s, 'S_mean'] = c.loc[has_s, 'S_measured']
        c.loc[has_s, 'S_std'] = 0.0
        c.loc[has_t, 'logT_mean'] = np.log1p(c.loc[has_t, 'T_measured_h'])
        c.loc[has_t, 'logT_std'] = 0.0
        c['T_pred_h'] = np.expm1(c['logT_mean'])
        c['status'] = np.select([has_s & has_t, has_s, has_t], ['S+T measured', 'S only', 'T only'], 'untested')
        self.gp_s, self.gp_t = gp_s, gp_t
        return c

    def best_observed_utility(self):
        both = self.selectivity.merge(self.stability, on=COND_COLS)
        if both.empty:
            return 0.0, both
        both['utility'] = self.utility(both['S'], both['T_h'])
        return float(both['utility'].max()), both

    def _ei(self, s_mean, s_std, logt_mean, logt_std):
        """Monte-Carlo Expected Improvement of the utility over the best measured utility."""
        best, _ = self.best_observed_utility()
        rng = np.random.default_rng(self.settings.seed)
        z1 = rng.standard_normal((self.settings.n_samples, 1))
        z2 = rng.standard_normal((self.settings.n_samples, 1))
        s_mean, s_std = np.asarray(s_mean, float), np.asarray(s_std, float)
        logt_mean, logt_std = np.asarray(logt_mean, float), np.asarray(logt_std, float)
        out = np.empty(len(s_mean))
        # Chunks keep memory small on a fine grid (tens of thousands of candidates).
        for start in range(0, len(s_mean), 1000):
            sl = slice(start, start + 1000)
            S = s_mean[sl] + z1 * s_std[sl]
            T = np.expm1(logt_mean[sl] + z2 * logt_std[sl])
            out[sl] = np.maximum(self.utility(S, T) - best - self.settings.xi, 0).mean(axis=0)
        return out

    def diverse_top(self, table, n):
        """Highest-EI rows, skipping any closer than min_separation to one already chosen."""
        # Break near-ties in EI by predicted utility so the ranking is not arbitrary.
        ranked = table.sort_values(['EI', 'utility_pred'], ascending=False, kind='stable')
        X = self.features(ranked)
        ei = ranked['EI'].to_numpy()
        partial = (ranked['status'].isin(['S only', 'T only']).to_numpy()
                   if 'status' in ranked else np.zeros(len(ranked), bool))
        chosen = []
        for i in range(len(ranked)):
            if any(np.linalg.norm(X[i] - X[j]) < self.settings.min_separation for j in chosen):
                continue
            # Prefer a nearby, already half-measured condition with almost the same EI:
            # it needs only the missing measurement instead of both.
            if not partial[i]:
                near = np.flatnonzero(partial & (np.linalg.norm(X - X[i], axis=1) < self.settings.min_separation)
                                      & (ei >= 0.9 * ei[i]))
                near = [j for j in near if j not in chosen]
                if near:
                    i = max(near, key=lambda j: ei[j])
            chosen.append(i)
            if len(chosen) == n:
                break
        return ranked.iloc[chosen]

    def suggest(self, n=3):
        """Top-n conditions by Monte-Carlo Expected Improvement of the weighted utility."""
        c = self.predict()
        c['EI'] = self._ei(c['S_mean'], c['S_std'], c['logT_mean'], c['logT_std'])
        c['utility_pred'] = self.utility(c['S_mean'], c['T_pred_h'])
        eligible = c[c['status'] != 'S+T measured']
        if len(eligible) < n:
            raise ValueError('Not enough unmeasured conditions left to suggest.')
        top = self.diverse_top(eligible, n)
        need = {'untested': 'measure FE profile + stability', 'S only': 'measure stability',
                'T only': 'measure FE profile'}
        top = top.assign(next_measurement=top['status'].map(need))
        return top, c

    def add_results(self, new_selectivity=None, new_stability=None):
        """Append newly measured S and/or T rows (columns: COND_COLS + S, or COND_COLS + T_h, T_censored)."""
        for new, attr, col in ((new_selectivity, 'selectivity', 'S'), (new_stability, 'stability', 'T_h')):
            if new is None or not len(new):
                continue
            new = new.assign(temperature_C=new['temperature_C'].astype(float).round(3),
                             KOH_M=new['KOH_M'].astype(float).round(3))
            self._check_new(new, getattr(self, attr), col)
            setattr(self, attr, pd.concat([getattr(self, attr), new], ignore_index=True))
            # A measured point between grid values becomes a candidate so its status is tracked.
            self.candidates = (pd.concat([self.candidates, new[COND_COLS]], ignore_index=True)
                               .drop_duplicates().reset_index(drop=True))

    def _check_new(self, new, old, value_col):
        if not set(COND_COLS + [value_col]) <= set(new.columns):
            raise ValueError(f'New rows need columns {COND_COLS + [value_col]}.')
        if not np.isfinite(new[value_col].astype(float)).all():
            raise ValueError(f'{value_col} must be finite numbers.')
        keys = _key(new)
        if len(set(keys)) != len(keys) or set(keys) & set(_key(old)):
            raise ValueError('Each condition may be added once; it is already measured or duplicated.')
        bad = new[~new['membrane'].isin(self.membranes)
                  | ~new['temperature_C'].astype(float).between(*self.t_range)
                  | ~new['KOH_M'].astype(float).between(*self.k_range)]
        if len(bad):
            raise ValueError(f'Conditions outside the search space (known membranes, '
                             f'{self.t_range[0]:g}-{self.t_range[1]:g} C, {self.k_range[0]:g}-{self.k_range[1]:g} M): '
                             f'{sorted(_key(bad))}')

    # ------------------------------------------------------------ validation
    def predict_conditions(self, conditions):
        """Pure model predictions at any conditions (measured values are NOT substituted).

        Temperature and KOH may lie between grid values. An unknown membrane gets an all-zero
        membrane encoding, so its prediction leans on the overall mean; it is flagged.
        """
        c = conditions[COND_COLS].copy().reset_index(drop=True)
        c['temperature_C'] = c['temperature_C'].astype(float)
        c['KOH_M'] = c['KOH_M'].astype(float)
        gp_s = self._fit(self.selectivity, self.selectivity['S'].to_numpy(float), self.settings.model_selectivity)
        gp_t = self._fit(self.stability, np.log1p(self.stability['T_h'].to_numpy(float)), self.settings.model_stability)
        c['S_pred'], c['S_std'] = gp_s.predict(c)
        c['S_pred'] = c['S_pred'].clip(0, 100)  # S is a 0-100 score
        c['logT_mean'], c['logT_std'] = gp_t.predict(c)
        c['T_pred_h'] = np.expm1(c['logT_mean'])
        c['T_low_h'] = np.maximum(np.expm1(c['logT_mean'] - c['logT_std']), 0)   # -1 sd
        c['T_high_h'] = np.expm1(c['logT_mean'] + c['logT_std'])                 # +1 sd
        c['utility_pred'] = self.utility(c['S_pred'], c['T_pred_h'])
        c['EI'] = self._ei(c['S_pred'], c['S_std'], c['logT_mean'], c['logT_std'])
        c['unknown_membrane'] = ~c['membrane'].isin(self.membranes)
        c['outside_range'] = ~(c['temperature_C'].between(*self.t_range) & c['KOH_M'].between(*self.k_range))
        keys = _key(c)
        c['S_in_training'] = [k in set(_key(self.selectivity)) for k in keys]
        c['T_in_training'] = [k in set(_key(self.stability)) for k in keys]
        # Has this membrane been measured at all for each objective? If not, only an average is possible.
        c['S_membrane_seen'] = c['membrane'].isin(set(self.selectivity['membrane']))
        c['T_membrane_seen'] = c['membrane'].isin(set(self.stability['membrane']))
        return c

    def validate(self, measured):
        """Predict held-out conditions and compare with their measurements.

        measured: COND_COLS plus any of S_actual, T_actual_h, T_actual_censored.
        The model is NOT updated with these rows.
        """
        pred = self.predict_conditions(measured)
        for col in ('S_actual', 'T_actual_h', 'T_actual_censored'):
            pred[col] = measured[col].to_numpy() if col in measured else np.nan
        return pred, validation_metrics(pred)

    def leave_one_out(self):
        """Hide each measured point in turn, refit, predict it. Shows how well the model generalizes now."""
        rows = []
        for i in range(len(self.selectivity)):
            sub = ConditionBO(self.selectivity.drop(index=i), self.stability, self.candidates, self.settings)
            p = sub.predict_conditions(self.selectivity.iloc[[i]])
            rows.append(p.assign(S_actual=self.selectivity['S'].iloc[i], T_actual_h=np.nan,
                                 T_actual_censored=np.nan, held_out='S'))
        for i in range(len(self.stability)):
            sub = ConditionBO(self.selectivity, self.stability.drop(index=i), self.candidates, self.settings)
            p = sub.predict_conditions(self.stability.iloc[[i]])
            rows.append(p.assign(S_actual=np.nan, T_actual_h=self.stability['T_h'].iloc[i],
                                 T_actual_censored=self.stability['T_censored'].iloc[i], held_out='T'))
        table = pd.concat(rows, ignore_index=True)
        return table, validation_metrics(table)


def as_bool(values):
    """Missing -> False, anything else -> bool (avoids pandas downcasting warnings)."""
    return np.array([bool(v) if pd.notna(v) else False for v in values], dtype=bool)


def validation_metrics(table):
    """Errors, rank agreement and interval coverage for predicted vs measured S and T."""
    from scipy.stats import spearmanr
    out = {}
    s = table[table['S_actual'].notna()] if 'S_actual' in table else table.iloc[0:0]
    if len(s):
        err = s['S_pred'] - s['S_actual'].astype(float)
        z = np.abs(err) / np.maximum(s['S_std'], 1e-9)
        seen = as_bool(s['S_membrane_seen']) if 'S_membrane_seen' in s else np.ones(len(s), bool)
        out['S'] = dict(n=len(s), MAE=float(np.abs(err).mean()), bias=float(err.mean()),
                        n_seen_membrane=int(seen.sum()),
                        MAE_seen_membrane=float(np.abs(err)[seen].mean()) if seen.any() else np.nan,
                        MAE_new_membrane=float(np.abs(err)[~seen].mean()) if (~seen).any() else np.nan,
                        within_1sd=float((z <= 1).mean()), within_2sd=float((z <= 2).mean()),
                        spearman=float(spearmanr(s['S_pred'], s['S_actual']).statistic) if len(s) >= 3 else np.nan)
    t = table[table['T_actual_h'].notna()] if 'T_actual_h' in table else table.iloc[0:0]
    if len(t):
        censored = as_bool(t['T_actual_censored'])
        log_err = t['logT_mean'].to_numpy() - np.log1p(t['T_actual_h'].astype(float).to_numpy())
        exact = ~censored
        z = np.abs(log_err) / np.maximum(t['logT_std'].to_numpy(), 1e-9)
        out['T'] = dict(
            n=len(t), n_censored=int(censored.sum()),
            # Fold error: 2.0 means the prediction is off by a factor of two (either direction).
            median_fold_error=float(np.exp(np.median(np.abs(log_err[exact])))) if exact.any() else np.nan,
            within_2sd=float((z[exact] <= 2).mean()) if exact.any() else np.nan,
            # A censored measurement is only a lower bound: consistent if the prediction is not far below it.
            censored_consistent=float((log_err[censored] >= -2 * t['logT_std'].to_numpy()[censored]).mean())
            if censored.any() else np.nan,
            spearman=float(spearmanr(t['T_pred_h'], t['T_actual_h']).statistic) if len(t) >= 3 else np.nan)
    return out


class _GPModel:
    def __init__(self, gp, features):
        self.gp, self.features = gp, features

    def predict(self, frame):
        return self.gp.predict(self.features(frame), return_std=True)


class AdditiveModel:
    """y = intercept + membrane baseline + a1*t + a2*t^2 + b1*k + b2*k^2 (t, k scaled to [0, 1]).

    Bayesian linear regression on standardized y with fixed Gaussian priors:
      membrane baselines sd = sd_membrane (shrunk toward the common mean, so an unseen
      membrane gets the average with extra uncertainty), temperature/KOH coefficients sd = sd_effect,
      observation noise sd = noise (0.5 gave calibrated leave-one-out intervals on the paper data).
      Few parameters, so it is steadier than a GP on very small data.
    """
    def __init__(self, membranes, t_range, k_range, sd_membrane=0.5, sd_effect=2.0, noise=0.5):
        self.membranes, self.t_range, self.k_range = list(membranes), t_range, k_range
        self.sd_membrane, self.sd_effect, self.noise = sd_membrane, sd_effect, noise

    def design(self, frame):
        onehot = np.array([[m == name for name in self.membranes] for m in frame['membrane']], float)
        def scale(x, lo, hi):
            return (x - lo) / (hi - lo) if hi > lo else np.zeros_like(x)
        t = scale(frame['temperature_C'].to_numpy(float), *self.t_range)
        k = scale(frame['KOH_M'].to_numpy(float), *self.k_range)
        return np.column_stack([np.ones(len(frame)), onehot, t, t ** 2, k, k ** 2])

    def fit(self, frame, y):
        y = np.asarray(y, float)
        self.y_mean, self.y_sd = y.mean(), (y.std() if y.std() > 0 else 1.0)
        X = self.design(frame)
        n_mem = len(self.membranes)
        prior_sd = np.r_[10.0, [self.sd_membrane] * n_mem, [self.sd_effect] * 4]
        A = X.T @ X / self.noise ** 2 + np.diag(prior_sd ** -2.0)
        self.cov = np.linalg.inv(A)
        self.coef = self.cov @ X.T @ ((y - self.y_mean) / self.y_sd) / self.noise ** 2
        return self

    def predict(self, frame):
        X = self.design(frame)
        mean = X @ self.coef
        var = np.einsum('ij,jk,ik->i', X, self.cov, X) + self.noise ** 2
        return mean * self.y_sd + self.y_mean, np.sqrt(var) * self.y_sd


def pareto_mask(S, T):
    """True where no other point is at least as good in both objectives and better in one."""
    S, T = np.asarray(S, float), np.asarray(T, float)
    keep = np.ones(len(S), bool)
    for i in range(len(S)):
        dominated = (S >= S[i]) & (T >= T[i]) & ((S > S[i]) | (T > T[i]))
        keep[i] = not dominated.any()
    return keep


# ---------------------------------------------------------------- convenience loader
def load_all(data_dir='.', session_path=None, settings=None):
    """Build the optimizer from the CSV files and an optional stage-1 session.json."""
    d = Path(data_dir)
    settings = settings or BOSettings()
    sources = condition_table(pd.read_csv(d / 'source_conditions_17.csv', dtype={'experiment_id': str}))
    if session_path and Path(session_path).exists():
        learner, note = PreferenceLearner.load(session_path), f'stage-1 session: {session_path}'
    else:
        learner = PreferenceLearner(pd.read_csv(d / 'training_profiles.csv', dtype={'experiment_id': str}))
        note = 'no stage-1 session found: default thresholds and prior only (no human judgments)'
    S = selectivity_scores(sources, learner)
    runs = pd.read_csv(d / 'stability_runs.csv')
    series = pd.read_csv(d / 'stability_timeseries.csv')
    T = stability_table(runs, series, settings)
    measured = pd.concat([S[COND_COLS], T[COND_COLS]], ignore_index=True)
    grid = candidate_grid(set(measured['membrane']),
                          (measured['temperature_C'].min(), measured['temperature_C'].max()),
                          (measured['KOH_M'].min(), measured['KOH_M'].max()),
                          settings.temperature_step, settings.koh_step, include=measured)
    return ConditionBO(S, T, grid, settings), learner, note
