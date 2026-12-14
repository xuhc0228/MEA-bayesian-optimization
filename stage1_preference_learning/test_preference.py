"""Run: python -m unittest -v test_preference.py"""
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from preference import PreferenceLearner, Config, demo_data, A_COLS, H_COLS, LEARNED_SPAN

class PreferenceTests(unittest.TestCase):
    def test_known_order_and_zero_regime(self):
        f=demo_data().iloc[:5].drop(columns=H_COLS)
        m=PreferenceLearner(f,Config(threshold=50))
        self.assertEqual(list(m.score().experiment_id),list(reversed(f.experiment_id)))
        self.assertTrue(((m.score().preference_score>=0)&(m.score().preference_score<=100)).all())

    def test_learning_budget_and_skip(self):
        m=PreferenceLearner(demo_data())
        initial=m.weights.copy(); seen=set()
        for _ in range(5):
            p=m.next_pair(); self.assertIsNotNone(p)
            key=tuple(sorted((p['a'],p['b']))); self.assertNotIn(key,seen); seen.add(key)
            m.record(p['a'],p['b'],'A')
        self.assertEqual(m.used_labels,5)
        self.assertFalse(np.allclose(initial,m.weights))
        p=m.next_pair(); before=m.weights.copy()
        m.record(p['a'],p['b'],'skip')
        self.assertTrue(np.allclose(before,m.weights))
        m.undo(); self.assertEqual(m.used_labels,5)
        self.assertEqual(len(m.history),5)

    def test_selected_pair_obeys_hard_rules(self):
        m=PreferenceLearner(demo_data())
        for _ in range(8):
            p=m.next_pair(); i,j=m.lookup[p['a']],m.lookup[p['b']]
            # Only pairs whose order judgments can still change are asked.
            self.assertLessEqual(abs(m.base[i]-m.base[j]),LEARNED_SPAN)
            self.assertIsNone(m.rule(i,j)); m.record(p['a'],p['b'],'tie')

    def test_conflict_persists_but_not_trained(self):
        m=PreferenceLearner(demo_data(),Config(threshold=50))
        r=m.record('DEMO-001','DEMO-005','A')
        self.assertTrue(r['rule_conflict']); self.assertFalse(r['used'])
        self.assertEqual(m.used_labels,0)

    def test_monotonicity_and_tier_dominance(self):
        m=PreferenceLearner(demo_data())
        p=m.next_pair();m.record(p['a'],p['b'],'B')
        f=m.data.copy(); before=m.score(f).set_index('experiment_id').preference_score
        f[A_COLS]=np.minimum(f[A_COLS]+2,100)
        f[H_COLS]=np.maximum(f[H_COLS]-2,0)
        after=m.score(f).set_index('experiment_id').preference_score
        self.assertTrue((after.loc[before.index]>=before-1e-10).all())
        # Judgments can never move a profile past one whose base score is more than LEARNED_SPAN higher.
        table=m.score()
        b=table.base_score.to_numpy(); s=table.preference_score.to_numpy()
        far=(b[:,None]-b[None,:])>LEARNED_SPAN
        self.assertTrue((s[:,None]>s[None,:])[far].all())

    def test_original_principles_still_hold(self):
        # Excellent = 50%, qualified = 40% (acetate only).
        rows={'peak50':[50,20,20,20],'flat40':[40,40,40,40],'all50':[50,50,50,50],'peak60':[60,30,30,30]}
        f=pd.DataFrame([dict(experiment_id=k,**dict(zip(A_COLS,v))) for k,v in rows.items()])
        s=PreferenceLearner(f,Config(acetate_pass=40,acetate_excellent=50)).score().set_index('experiment_id').preference_score
        self.assertGreater(s['peak50'],s['flat40'])   # one excellent beats four merely qualified
        self.assertGreater(s['all50'],s['peak60'])    # wide excellent coverage beats one peak

    def test_continuous_score_separates_poor_profiles(self):
        f=pd.DataFrame([dict(experiment_id=k,**dict(zip(A_COLS,v)),**dict(zip(H_COLS,[15]*4)))
                        for k,v in {'bad':[5]*4,'poor':[10]*4,'near':[19]*4}.items()])
        s=PreferenceLearner(f).score().set_index('experiment_id')
        self.assertTrue((s.qualified_count==0).all())
        self.assertGreater(s.preference_score['near'],s.preference_score['poor']+5)
        self.assertGreater(s.preference_score['poor'],s.preference_score['bad']+3)

    def test_levels_match_counts_at_thresholds(self):
        f=pd.DataFrame([dict(experiment_id='x',**dict(zip(A_COLS,[20,30,10,40])),**dict(zip(H_COLS,[20,10,10,30])))])
        m=PreferenceLearner(f); row=m.score().iloc[0]
        self.assertEqual([row.level_100,row.level_200,row.level_300],[1.0,2.0,0.5])
        self.assertAlmostEqual(row.level_400,0.5)  # acetate excellent but H2 30% is halfway from 40% to 20%
        self.assertAlmostEqual(row.base_score,1+5+.5+.5)

    def test_save_restore_and_no_test_leakage(self):
        m=PreferenceLearner(demo_data()); m.round_target=5
        for c in ['A','B','tie']:
            p=m.next_pair();m.record(p['a'],p['b'],c)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'s.json';m.save(path); r=PreferenceLearner.load(path)
            np.testing.assert_allclose(m.score().preference_score,r.score().preference_score,atol=1e-8)
            self.assertEqual(r.round_target,5)
            self.assertEqual(m.history,r.history)
        weights=m.weights.copy(); history=m.history.copy()
        m.score(demo_data().iloc[:2]); np.testing.assert_equal(m.weights,weights)
        self.assertEqual(m.history,history)

    def test_append_preserves_labels_and_rejects_changed_measurements(self):
        f=demo_data();m=PreferenceLearner(f.iloc[:35])
        p=m.next_pair();m.record(p['a'],p['b'],'A')
        newer=m.with_appended_data(f)
        self.assertEqual(len(newer.data),len(f))
        self.assertEqual(newer.history,m.history)
        np.testing.assert_allclose(newer.weights,m.weights)
        bad=f.copy();bad.loc[0,'acetate_100']+=1
        with self.assertRaises(ValueError):m.with_appended_data(bad)

    def test_validation(self):
        f=demo_data()
        for col,value in [('acetate_100',np.nan),('acetate_100',101),('acetate_100',-1)]:
            bad=f.copy();bad.loc[0,col]=value
            with self.assertRaises(ValueError): PreferenceLearner(bad)
        with self.assertRaises(ValueError): PreferenceLearner(f.drop(columns=['hydrogen_100']))
        with self.assertRaises(ValueError): PreferenceLearner(pd.concat([f,f.iloc[:1]]))
        m=PreferenceLearner(f)
        with self.assertRaises(ValueError): m.score(f.drop(columns=H_COLS))

    def test_no_pairs_for_determined_data(self):
        m=PreferenceLearner(demo_data().iloc[:5].drop(columns=H_COLS),Config(threshold=50))
        self.assertIsNone(m.next_pair())

    def test_joint_thresholds_inclusive_and_subset(self):
        f=pd.DataFrame([dict(experiment_id='boundary',
                            **dict(zip(A_COLS,[20,30,30,29.999])),
                            **dict(zip(H_COLS,[20.,10.,10.001,10.])))])
        m=PreferenceLearner(f)
        row=m.score().iloc[0]
        self.assertEqual(row.qualified_count,4)
        self.assertEqual(row.excellent_count,1)
        f.loc[0,'hydrogen_100']=20.001
        self.assertEqual(m.score(f).iloc[0].qualified_count,3)

    def test_invalid_threshold_order_and_nonfinite(self):
        for args in [dict(acetate_pass=40,acetate_excellent=30),
                     dict(hydrogen_pass=10,hydrogen_excellent=20),
                     dict(acetate_pass=float('nan')),dict(hydrogen_pass=101)]:
            with self.assertRaises(ValueError): Config(**args)

    def test_real_csv_supports_five_judgments(self):
        path=Path(__file__).with_name('training_profiles.csv')
        m=PreferenceLearner.from_csv(path)
        self.assertEqual(len(m.data),13)
        for c in ['A','B','tie','A','B']:
            p=m.next_pair();self.assertIsNotNone(p)
            m.record(p['a'],p['b'],c)
        self.assertEqual(m.used_labels,5)
        table=m.score()
        self.assertEqual(len(table),13)
        self.assertTrue((table.excellent_count<=table.qualified_count).all())
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'session.json';m.save(path);r=PreferenceLearner.load(path)
            self.assertEqual(r.config,m.config)
            self.assertEqual(json.loads(path.read_text())['format_version'],3)
            np.testing.assert_allclose(r.score().preference_score,table.preference_score)

    def test_unseen_tradeoff_learning(self):
        # Synthetic preference oracle, not evidence of performance on real experiments.
        f=demo_data(); f[A_COLS]=50+(f[A_COLS]%30)
        f[H_COLS]=np.minimum(f[H_COLS],95-f[A_COLS].to_numpy())
        m=PreferenceLearner(f)
        oracle=np.zeros(len(m.weights)); oracle[2]=8;oracle[-1]=6
        all_pairs=np.array(m.pool)
        rng=np.random.default_rng(8);rng.shuffle(all_pairs)
        hold=all_pairs[:min(120,len(all_pairs)//3)]
        heldkeys={tuple(x) for x in hold};m.pool=[p for p in m.pool if p not in heldkeys]
        d=m.features[hold[:,0]]-m.features[hold[:,1]]
        target=(d@oracle)>0
        baseline=((d@m.weights>0)==target).mean()
        for _ in range(35):
            p=m.next_pair()
            if p is None:break
            delta=m.features[m.lookup[p['a']]]-m.features[m.lookup[p['b']]]
            m.record(p['a'],p['b'],'A' if delta@oracle>0 else 'B')
        learned=((d@m.weights>0)==target).mean()
        self.assertGreater(learned,baseline)
        print(f'\nSynthetic held-out comparison accuracy: prior={baseline:.3f}, learned={learned:.3f}')

if __name__=='__main__': unittest.main()
