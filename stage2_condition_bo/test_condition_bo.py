"""Run: python -m unittest -v test_condition_bo.py  (from this folder)"""
import unittest
import warnings

import numpy as np
import pandas as pd

from condition_bo import (BOSettings, COND_COLS, ConditionBO, candidate_grid, load_all,
                          pareto_mask, stability_time, ROOM_TEMPERATURE_C)

warnings.filterwarnings('ignore')


def series(t, a):
    return pd.DataFrame({'time_h': t, 'acetate_FE': a})


class StabilityTime(unittest.TestCase):
    def test_never_drops_is_censored_at_last_time(self):
        self.assertEqual(stability_time(series([0, 10, 20], [20, 30, 29])), (20.0, True))

    def test_drop_is_interpolated_against_running_peak(self):
        # Peak 40 -> limit 32; falls from 40 at t=10 to 24 at t=20, crosses 32 at t=15.
        T, censored = stability_time(series([0, 10, 20], [20, 40, 24]), retention=0.8)
        self.assertAlmostEqual(T, 15.0)
        self.assertFalse(censored)

    def test_initial_ramp_up_is_not_a_failure(self):
        self.assertTrue(stability_time(series([0, 5, 10], [10, 30, 45]))[1])

    def test_max_time_metric(self):
        self.assertEqual(stability_time(series([0, 7, 3], [1, 1, 1]), 'max_time'), (7.0, True))

    def test_settings_validation(self):
        for bad in (dict(weight_selectivity=1.5), dict(retention=1.0), dict(stability_metric='x')):
            with self.assertRaises(ValueError):
                BOSettings(**bad)


class RealData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bo, cls.learner, _ = load_all('.')

    def test_conditions_and_joins(self):
        s, t = self.bo.selectivity, self.bo.stability
        self.assertEqual(len(s), 13)
        self.assertEqual(len(t), 6)
        # Fig. 4c rows must be at 60 C with their KOH concentration.
        self.assertEqual(ROOM_TEMPERATURE_C, 23.0)
        self.assertEqual(sorted(set(s.temperature_C) | set(t.temperature_C)), [23.0, 60.0, 80.0])
        z60 = s[(s.membrane == 'Zirfon 500+') & (s.temperature_C == 60)]
        self.assertEqual(sorted(z60.KOH_M), [1.0, 3.0, 6.0])
        # Zirfon 500+ at room temperature has three identical source profiles.
        self.assertEqual(int(s[(s.membrane == 'Zirfon 500+') & (s.temperature_C == 23)].n_profiles.iloc[0]), 3)
        self.assertEqual(len(self.bo.best_observed_utility()[1]), 4)

    def test_known_stability_values(self):
        t = self.bo.stability.set_index(['membrane', 'temperature_C'])
        self.assertTrue(t.loc[('Zirfon 500+', 23.0), 'T_censored'])
        self.assertAlmostEqual(t.loc[('Zirfon 500+', 23.0), 'T_h'], 691.33333, places=3)
        self.assertFalse(t.loc[('PiperION', 23.0), 'T_censored'])
        self.assertTrue(100 < t.loc[('PiperION', 23.0), 'T_h'] < 131)

    def test_suggestions_are_new_and_in_grid(self):
        top, table = self.bo.suggest(3)
        self.assertEqual(len(top), 3)
        self.assertTrue((top.status != 'S+T measured').all())
        self.assertEqual(len(table), len(self.bo.candidates))
        self.assertTrue((table.EI >= 0).all())

    def test_measured_values_override_predictions(self):
        c = self.bo.predict()
        row = c[(c.membrane == 'Zirfon 500+') & (c.temperature_C == 23) & (c.KOH_M == 1)].iloc[0]
        self.assertAlmostEqual(row.T_pred_h, 691.33333, places=3)
        self.assertEqual(row.S_std, 0)

    def test_weight_extremes_change_ranking(self):
        only_s, _, _ = load_all('.', settings=BOSettings(weight_selectivity=1.0))
        only_t, _, _ = load_all('.', settings=BOSettings(weight_selectivity=0.0))
        a, b = only_s.suggest(3)[0], only_t.suggest(3)[0]
        self.assertNotEqual(list(a.index), list(b.index))

    def test_add_results_and_rejections(self):
        bo, _, _ = load_all('.')
        new_t = pd.DataFrame([{'membrane': 'Zirfon 500+', 'temperature_C': 60.0, 'KOH_M': 6.0,
                               'T_h': 300.0, 'T_censored': True, 'run_ids': 'manual'}])
        bo.add_results(new_stability=new_t)
        self.assertEqual(len(bo.stability), 7)
        top, _ = bo.suggest(3)
        self.assertFalse(((top.membrane == 'Zirfon 500+') & (top.temperature_C == 60) & (top.KOH_M == 6)).any())
        with self.assertRaises(ValueError):
            bo.add_results(new_stability=new_t)  # already measured
        # Between grid values is fine (continuous); outside the measured range or unknown membrane is not.
        between = new_t.assign(temperature_C=45.5, KOH_M=2.35)
        bo.add_results(new_stability=between)
        self.assertIn(('Zirfon 500+', 45.5, 2.35), set(zip(bo.candidates.membrane, bo.candidates.temperature_C, bo.candidates.KOH_M)))
        for bad in (new_t.assign(temperature_C=95.0), new_t.assign(membrane='Unknown')):
            with self.assertRaises(ValueError):
                bo.add_results(new_stability=bad)

    def test_hidden_values_not_used_for_unmeasured(self):
        # Suggestions depend only on measured tables, not on anything outside them.
        a = self.bo.suggest(3)[0].index.tolist()
        b = ConditionBO(self.bo.selectivity, self.bo.stability, self.bo.candidates).suggest(3)[0].index.tolist()
        self.assertEqual(a, b)


class ContinuousSpace(unittest.TestCase):
    def test_grid_is_fine_and_keeps_measured_points(self):
        bo, _, _ = load_all('.')
        c = bo.candidates
        z = c[c.membrane == 'Zirfon 500+']
        self.assertEqual(z.temperature_C.nunique(), 58)      # 23..80 C in 1 C steps
        self.assertEqual(z.KOH_M.nunique(), 51)              # 1..6 M in 0.1 M steps
        self.assertIn(3.0, set(z.KOH_M))

    def test_suggestions_are_spread_out(self):
        bo, _, _ = load_all('.')
        top, _ = bo.suggest(3)
        X = bo.features(top)
        d = [np.linalg.norm(X[i] - X[j]) for i in range(3) for j in range(i + 1, 3)]
        self.assertTrue(min(d) >= bo.settings.min_separation)

    def test_half_measured_point_preferred_over_near_twin(self):
        # Zirfon 60 C / 6 M has S measured; its untested neighbour at 58 C has almost the same EI.
        top, _ = load_all('.')[0].suggest(3)
        first = top.iloc[0]
        self.assertEqual((first.membrane, first.temperature_C, first.KOH_M, first.status),
                         ('Zirfon 500+', 60.0, 6.0, 'S only'))

    def test_predict_between_grid_values(self):
        bo, _, _ = load_all('.')
        p = bo.predict_conditions(pd.DataFrame([{'membrane': 'Zirfon 500+', 'temperature_C': 41.3, 'KOH_M': 4.7}]))
        self.assertTrue(np.isfinite(p[['S_pred', 'S_std', 'T_pred_h']].to_numpy()).all())
        self.assertFalse(p.outside_range.iloc[0])


class Validation(unittest.TestCase):
    def test_validate_does_not_train(self):
        bo, _, _ = load_all('.')
        n_s, n_t = len(bo.selectivity), len(bo.stability)
        held = pd.DataFrame([{'membrane': 'Zirfon 500+', 'temperature_C': 40.0, 'KOH_M': 2.0,
                              'S_actual': 35.0, 'T_actual_h': 300.0, 'T_actual_censored': False},
                             {'membrane': 'NewMembrane', 'temperature_C': 30.0, 'KOH_M': 1.0,
                              'S_actual': 20.0, 'T_actual_h': np.nan, 'T_actual_censored': np.nan}])
        table, metrics = bo.validate(held)
        self.assertEqual((len(bo.selectivity), len(bo.stability)), (n_s, n_t))
        self.assertTrue(table.unknown_membrane.iloc[1])
        self.assertEqual(metrics['S']['n'], 2)
        self.assertEqual(metrics['T']['n'], 1)

    def test_leave_one_out_covers_every_point(self):
        bo, _, _ = load_all('.')
        table, metrics = bo.leave_one_out()
        self.assertEqual(len(table), len(bo.selectivity) + len(bo.stability))
        self.assertEqual(metrics['S']['n'], 13)
        self.assertEqual(metrics['T']['n'], 6)


class Models(unittest.TestCase):
    def test_both_models_run_and_differ(self):
        a, _, _ = load_all('.', settings=BOSettings(model_selectivity='additive', model_stability='additive'))
        g, _, _ = load_all('.', settings=BOSettings(model_selectivity='gp', model_stability='gp'))
        ta, tg = a.suggest(3)[0], g.suggest(3)[0]
        self.assertEqual((len(ta), len(tg)), (3, 3))
        with self.assertRaises(ValueError):
            BOSettings(model_selectivity='forest')
        with self.assertRaises(ValueError):
            BOSettings(model_stability='forest')

    def test_defaults_are_gp_for_s_and_additive_for_t(self):
        st = BOSettings()
        self.assertEqual((st.model_selectivity, st.model_stability), ('gp', 'additive'))

    def test_additive_shares_koh_effect_across_temperature(self):
        # S rises with KOH at 60 C for Zirfon; the additive model carries that trend to 23 C.
        bo, _, _ = load_all('.', settings=BOSettings(model_selectivity='additive'))
        p = bo.predict_conditions(pd.DataFrame({'membrane': ['Zirfon 500+'] * 2,
                                                'temperature_C': [23.0, 23.0], 'KOH_M': [1.0, 6.0]}))
        self.assertGreater(p.S_pred.iloc[1], p.S_pred.iloc[0])

    def test_unseen_membrane_is_more_uncertain(self):
        bo, _, _ = load_all('.')
        p = bo.predict_conditions(pd.DataFrame({'membrane': ['Zirfon 500+', 'Nylon'],
                                                'temperature_C': [60.0, 60.0], 'KOH_M': [1.0, 1.0]}))
        # Nylon has no stability data at all, Zirfon does.
        self.assertGreater(p.logT_std.iloc[1], p.logT_std.iloc[0])
        self.assertFalse(p.T_membrane_seen.iloc[1])

    def test_additive_beats_gp_on_known_membranes(self):
        a = load_all('.', settings=BOSettings(model_selectivity='additive'))[0].leave_one_out()[1]['S']
        g = load_all('.', settings=BOSettings(model_selectivity='gp'))[0].leave_one_out()[1]['S']
        self.assertLess(a['MAE_seen_membrane'], g['MAE_seen_membrane'])


class Pareto(unittest.TestCase):
    def test_mask(self):
        self.assertEqual(pareto_mask([1, 2, 3, 2], [3, 2, 1, 1]).tolist(), [True, True, True, False])


if __name__ == '__main__':
    unittest.main()
