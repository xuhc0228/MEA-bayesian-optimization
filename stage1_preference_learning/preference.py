"""Monotone, budgeted active preference learning for electrochemical FE vectors.

v3 scoring (continuous progress)
    Each current density j gets a progress level in [0, 2]:
      acetate: 0% -> acetate_pass maps to 0 -> 1, acetate_pass -> acetate_excellent maps to 1 -> 2.
      H2:      hydrogen_zero -> hydrogen_pass maps to 0 -> 1, hydrogen_pass -> hydrogen_excellent maps to 1 -> 2.
      level_j = min(acetate level, H2 level), so both criteria must hold at the same current.
    A level is worth g(level): 0 -> 1 linearly up to "qualified", then 1 -> excellent_weight up to "excellent".
    base = sum_j g(level_j); at whole levels this equals Q + (excellent_weight - 1) * E.
    score = 100 * (base + LEARNED_SPAN * u) / (4 * excellent_weight + LEARNED_SPAN),
    where u in [0, 1] is the monotone preference model learned from A/B judgments.
"""
from dataclasses import dataclass, asdict
from itertools import combinations
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.spatial import cKDTree

CURRENTS = (100, 200, 300, 400)
LEARNED_SPAN = 0.9  # largest change (in base units) that human judgments can make
A_COLS = [f'acetate_{j}' for j in CURRENTS]
H_COLS = [f'hydrogen_{j}' for j in CURRENTS]

@dataclass
class Config:
    acetate_pass: float = 20.0
    acetate_excellent: float = 30.0
    hydrogen_pass: float = 20.0
    hydrogen_excellent: float = 10.0
    regularization: float = 0.5
    seed: int = 42
    threshold: float = None  # Compatibility with v1's acetate-only threshold.
    hydrogen_zero: float = None   # H2 FE (%) with zero credit; default 2 x hydrogen_pass (max 100)
    excellent_weight: float = 5.0  # value of one excellent current, in qualified-current units

    def __post_init__(self):
        if self.threshold is not None:
            self.acetate_pass = self.acetate_excellent = self.threshold
            self.hydrogen_pass = self.hydrogen_excellent = 100.0
            self.threshold = None
        if self.hydrogen_zero is None:
            self.hydrogen_zero = min(100.0, 2 * self.hydrogen_pass)
        if not (np.isfinite(self.excellent_weight) and self.excellent_weight >= 1):
            raise ValueError('excellent_weight 必须 ≥ 1。')
        if not (np.isfinite(self.hydrogen_zero) and self.hydrogen_pass <= self.hydrogen_zero <= 100):
            raise ValueError('H₂零分点必须在 H₂达标上限 与 100% 之间。')
        values=[self.acetate_pass,self.acetate_excellent,self.hydrogen_pass,self.hydrogen_excellent]
        if not all(np.isfinite(v) and 0 <= v <= 100 for v in values):
            raise ValueError('所有FE门槛必须是0–100之间的有限百分数。')
        if self.acetate_excellent < self.acetate_pass:
            raise ValueError('乙酸优秀下限必须 ≥ 乙酸达标下限。')
        if self.hydrogen_excellent > self.hydrogen_pass:
            raise ValueError('H₂优秀上限必须 ≤ H₂达标上限。')


def validate(frame):
    f = frame.copy()
    required = ['experiment_id'] + A_COLS
    missing = set(required) - set(f.columns)
    if missing:
        raise ValueError('缺少列: ' + ', '.join(sorted(missing)))
    if len(f) == 0:
        raise ValueError('数据为空。')
    if f.experiment_id.isna().any():
        raise ValueError('experiment_id 不能为空。')
    f['experiment_id'] = f.experiment_id.astype(str).str.strip()
    if (f.experiment_id == '').any() or f.experiment_id.duplicated().any():
        raise ValueError('experiment_id 必须非空且唯一。')
    present = [c for c in H_COLS if c in f]
    if present and len(present) != 4:
        raise ValueError('氢气列必须四列齐全，或全部省略。')
    for c in A_COLS + present:
        f[c] = pd.to_numeric(f[c], errors='raise')
        if not np.isfinite(f[c]).all() or not f[c].between(0, 100).all():
            raise ValueError(f'{c} 必须是0–100的有限百分数，不能缺失。')
    if present and (f[A_COLS].to_numpy() + f[H_COLS].to_numpy() > 101).any():
        raise ValueError('同一工况乙酸FE与氢气FE之和超过101%，请检查单位/测量数据。')
    return f.reset_index(drop=True)


def demo_data():
    """Illustrative synthetic data only; never empirical chemistry data."""
    rng = np.random.default_rng(17)
    rows = []
    curves = [[40]*4, [50,20,20,20], [60,30,30,30], [50]*4, [60,50,50,50]]
    curves += rng.uniform(30, 78, (43,4)).round(1).tolist()
    for i,a in enumerate(curves):
        a = np.array(a)
        h = np.minimum(rng.uniform(4,30,4), 95-a).round(1)
        rows.append(dict(experiment_id=f'DEMO-{i+1:03d}',
                         membrane=f'M{i%3+1}', concentration_M=round(.1+.1*(i%5),2),
                         **dict(zip(A_COLS,a)), **dict(zip(H_COLS,h))))
    return pd.DataFrame(rows)


class PreferenceLearner:
    """Continuous threshold-progress score + positive-coefficient Bradley–Terry model.

    Labels: A/B/tie (tie = soft target .5, NOT a Davidson tie model), skip.
    Local inverse-Hessian uncertainty is used only as a query heuristic.
    """
    def __init__(self, frame, config=None):
        self.data = validate(frame)
        self.config = config or Config()
        self.config.__post_init__()
        if not np.isfinite(self.config.regularization) or self.config.regularization <= 0:
            raise ValueError('regularization 必须为正。')
        self.has_h = all(c in self.data for c in H_COLS)
        self.features, self.feature_names = self._features(self.data)
        self.ids = list(self.data.experiment_id)
        self.lookup = {s:i for i,s in enumerate(self.ids)}
        a = self.data[A_COLS].to_numpy()/100
        self.pass_counts, self.excellent_counts = self._counts(self.data)
        self.base, _ = self._base(self.data)
        self.tiers = np.floor(self.base).astype(int)  # coarse strata for large candidate pools only
        self.peaks = a.max(axis=1)
        self.benefits = np.c_[a, -self.data[H_COLS].to_numpy()/100] if self.has_h else a
        self.round_target = 0
        self.dataset_kind = "user"
        # Explicit, weak startup prior. This is not learned research evidence.
        k = len(self.feature_names)
        self.prior = np.zeros(k)
        self.prior[:4] = [2.0, .5, .2, .5]
        self.prior[4:8] = .15
        if self.has_h:
            self.prior[8:] = [.4,.2,.4]
        self.weights = self.prior.copy()
        self.cov = np.eye(k)/self.config.regularization
        self.history = []
        self.used_labels = 0
        self.pool = self._make_pool()
        self.pool = [(i,j) for i,j in self.pool if self.rule(i,j) is None]
        self.pool_note = ('全量比较对检索' if len(self.data)<=500 else
                         '已读取全部样本；大数据使用分层邻近对、代表样本和随机对候选池')

    @classmethod
    def from_csv(cls, path, config=None):
        """Read the prepared wide CSV; human judgments are still needed to learn."""
        return cls(pd.read_csv(path, dtype={'experiment_id': str}), config)

    def _counts(self, frame):
        a=frame[A_COLS].to_numpy(float)
        passed=a>=self.config.acetate_pass
        excellent=a>=self.config.acetate_excellent
        if self.has_h:
            h=frame[H_COLS].to_numpy(float)
            passed &= h<=self.config.hydrogen_pass
            excellent &= h<=self.config.hydrogen_excellent
        return passed.sum(1), excellent.sum(1)

    @staticmethod
    def _ramp(x, lo, hi):
        """0 at lo, 1 at hi (works for increasing or decreasing direction); step if lo == hi."""
        if hi == lo:
            return (x >= hi).astype(float)
        return np.clip((x - lo) / (hi - lo), 0, 1)

    def _levels(self, frame):
        """Progress level in [0, 2] for every current density (see module docstring)."""
        c = self.config
        a = frame[A_COLS].to_numpy(float)
        level = np.where(a >= c.acetate_pass,
                         1 + (self._ramp(a, c.acetate_pass, c.acetate_excellent) if c.acetate_excellent > c.acetate_pass
                              else 1.0),
                         self._ramp(a, 0.0, c.acetate_pass))
        if self.has_h:
            h = frame[H_COLS].to_numpy(float)
            # Use -h so that lower H2 means more progress.
            h_level = np.where(h <= c.hydrogen_pass,
                               1 + (self._ramp(-h, -c.hydrogen_pass, -c.hydrogen_excellent)
                                    if c.hydrogen_excellent < c.hydrogen_pass else 1.0),
                               self._ramp(-h, -c.hydrogen_zero, -c.hydrogen_pass)
                               if c.hydrogen_zero > c.hydrogen_pass else 0.0)
            level = np.minimum(level, h_level)
        return level

    def _base(self, frame):
        """Continuous base score: sum over currents of g(level), g(1) = 1, g(2) = excellent_weight."""
        level = self._levels(frame)
        w = self.config.excellent_weight
        value = np.where(level <= 1, level, 1 + (w - 1) * (level - 1))
        return value.sum(1), level

    def _features(self, frame):
        a = frame[A_COLS].to_numpy(float)/100
        columns = [a.max(1), a.mean(1), a.min(1), a[:,1]]
        names = ['acetate_peak','acetate_mean','acetate_worst','acetate_200']
        # Fixed hinge bases: continuous, nonlinear and coordinatewise monotone.
        for t in (.2,.4,.5,.6):
            columns.append(np.maximum(a-t,0).mean(1)/(1-t))
            names.append(f'acetate_above_{int(t*100)}')
        if self.has_h:
            q = 1-frame[H_COLS].to_numpy(float)/100
            columns.extend([q.mean(1),q.min(1),q[:,1]])
            names += ['hydrogen_suppression_mean','hydrogen_suppression_worst','hydrogen_suppression_200']
        return np.column_stack(columns), names

    def _make_pool(self):
        n = len(self.data)
        if n<=500:
            return list(combinations(range(n),2))
        rng = np.random.default_rng(self.config.seed)
        pairs = set()
        def add(i,j):
            if i!=j: pairs.add(tuple(sorted((int(i),int(j)))))
        for tier in np.unique(self.tiers):
            group = np.flatnonzero(self.tiers==tier)
            # Every record participates; neighbors in several summaries plus random peers.
            for column in range(self.features.shape[1]):
                order = group[np.argsort(self.features[group,column],kind='stable')]
                for offset in (1,2,4):
                    for i,j in zip(order[:-offset],order[offset:]): add(i,j)
            for i in group:
                for j in rng.choice(group,size=min(8,len(group)),replace=False): add(i,j)
        # Greedy farthest-point representatives cover the feature space.
        reps = [0]
        distance = ((self.features-self.features[0])**2).sum(1)
        for _ in range(min(100,n)-1):
            i = int(distance.argmax())
            if distance[i]<1e-14: break
            reps.append(i)
            distance = np.minimum(distance,((self.features-self.features[i])**2).sum(1))
        for i,j in combinations(reps,2): add(i,j)
        return sorted(pairs)

    def rule(self, i, j):
        """Return known winner 1=A, -1=B, 0=tie, or None=learnable tradeoff.

        A pair is only worth asking about when judgments can change its order, i.e. when
        neither profile dominates and the base scores differ by at most LEARNED_SPAN.
        """
        ai, aj = self.benefits[i], self.benefits[j]
        if np.array_equal(ai,aj): return 0
        if np.all(ai>=aj): return 1
        if np.all(aj>=ai): return -1
        gap = self.base[i]-self.base[j]
        if abs(gap) > LEARNED_SPAN: return int(np.sign(gap))
        if np.allclose(self.features[i],self.features[j],atol=1e-12,rtol=0): return int(np.sign(gap))
        return None

    def fit(self):
        rows = [r for r in self.history if r['used']]
        self.used_labels = len(rows)
        if not rows:
            self.weights = self.prior.copy()
            self.cov = np.eye(len(self.prior))/self.config.regularization
            return
        d = np.array([self.features[self.lookup[r['a']]]-self.features[self.lookup[r['b']]] for r in rows])
        y = np.array([{'A':1.,'B':0.,'tie':.5}[r['choice']] for r in rows])
        reg = self.config.regularization
        def loss(w):
            z=d@w
            return (np.sum(np.logaddexp(0,z)-y*z)+reg/2*np.sum((w-self.prior)**2),
                    d.T@(expit(z)-y)+reg*(w-self.prior))
        result = minimize(loss,self.weights,jac=True,method='L-BFGS-B',
                          bounds=[(0,None)]*len(self.prior), options={'maxiter':1000})
        if not result.success or not np.isfinite(result.x).all():
            raise RuntimeError('偏好模型拟合失败: '+str(result.message))
        self.weights=result.x
        p=expit(d@self.weights)
        self.cov=np.linalg.inv(d.T@((p*(1-p))[:,None]*d)+reg*np.eye(d.shape[1]))

    def record(self, a, b, choice):
        if choice not in ('A','B','tie','skip'): raise ValueError('无效选择。')
        if a not in self.lookup or b not in self.lookup or a==b: raise ValueError('无效实验ID。')
        if any({r['a'],r['b']}=={a,b} for r in self.history):
            raise ValueError('此比较已记录；先撤销或使用新的一对。')
        rule = self.rule(self.lookup[a],self.lookup[b])
        conflict = choice!='skip' and rule is not None and {'A':1,'B':-1,'tie':0}[choice]!=rule
        item=dict(a=a,b=b,choice=choice,used=choice!='skip' and rule is None,
                  rule_conflict=bool(conflict))
        self.history.append(item)
        try: self.fit()
        except Exception:
            self.history.pop(); self.fit(); raise
        return item

    def undo(self):
        if self.history:
            self.history.pop(); self.fit()

    def next_pair(self):
        seen={tuple(sorted((self.lookup[r['a']],self.lookup[r['b']]))) for r in self.history}
        candidates=[(i,j) for i,j in self.pool if (i,j) not in seen]
        if not candidates: return None
        ix=np.array(candidates)
        d=self.features[ix[:,0]]-self.features[ix[:,1]]
        var=np.maximum(np.einsum('ij,jk,ik->i',d,self.cov,d),0)
        mu=d@self.weights
        p=expit(mu/np.sqrt(1+np.pi*var/8))
        counts=np.zeros(len(self.data))
        for r in self.history:
            counts[self.lookup[r['a']]]+=1; counts[self.lookup[r['b']]]+=1
        diversity=1/np.sqrt(1+.35*(counts[ix[:,0]]+counts[ix[:,1]]))
        acquisition=4*p*(1-p)*(var/(1+var))*diversity
        k=int(acquisition.argmax()); i,j=candidates[k]
        return dict(a=self.ids[i],b=self.ids[j],probability_a=float(p[k]),
                    information_score=float(acquisition[k]),pool_size=len(candidates),
                    reason='基础分接近（差距在人工判断可改变的范围内）、互有优势；结合预测接近程度、参数不确定性和已展示次数筛选。')

    def score(self, frame=None):
        f=self.data.copy() if frame is None else validate(frame)
        if self.has_h and not all(c in f for c in H_COLS):
            raise ValueError('此模型需要四列氢气FE。')
        feat,_=self._features(f)
        a=f[A_COLS].to_numpy(float)/100
        passed, excellent = self._counts(f)
        base, level = self._base(f)
        learned=expit((feat-.5)@self.weights)
        f['qualified_count']=passed
        f['excellent_count']=excellent
        f['peak_acetate']=a.max(1)*100
        for j,current in enumerate(CURRENTS):
            f[f'level_{current}']=level[:,j]
        f['base_score']=base
        f['learned_utility']=learned
        top=4*self.config.excellent_weight+LEARNED_SPAN
        f['preference_score']=100*(base+LEARNED_SPAN*learned)/top
        for name in ('acetate_pass','acetate_excellent','hydrogen_pass','hydrogen_excellent','hydrogen_zero'):
            f['threshold_'+name]=getattr(self.config,name)
        f['hydrogen_thresholds_applied']=self.has_h
        # Distance to observed vectors is a support diagnostic, not calibrated confidence.
        distances=cKDTree(self.features).query(feat)[0]/np.sqrt(feat.shape[1])
        f['nearest_training_distance']=distances
        f['human_labels_used']=self.used_labels
        return f.sort_values('preference_score',ascending=False,kind='stable').reset_index(drop=True)

    def with_appended_data(self, frame):
        """Append new IDs without changing old measured vectors or old labels."""
        extra=validate(frame)
        if all(c in extra for c in H_COLS)!=self.has_h:
            raise ValueError('追加数据的氢气列配置必须与原会话一致。')
        cols=A_COLS+(H_COLS if self.has_h else [])
        old=self.data.set_index('experiment_id')
        for _,row in extra.iterrows():
            ident=row['experiment_id']
            if ident in self.lookup:
                if not np.array_equal(old.loc[ident,cols].to_numpy(float),row[cols].to_numpy(float)):
                    raise ValueError(f'{ident} 的FE已改变，不能沿用旧判断；请导入新会话。')
        new=extra[~extra.experiment_id.isin(self.ids)]
        if new.empty: raise ValueError('没有新的实验ID。')
        model=PreferenceLearner(pd.concat([self.data,new],ignore_index=True),self.config)
        for r in self.history: model.record(r['a'],r['b'],r['choice'])
        model.round_target=self.round_target
        model.dataset_kind=self.dataset_kind
        return model

    def save(self,path):
        target=Path(path); target.parent.mkdir(parents=True,exist_ok=True)
        payload={'format_version':3,'config':asdict(self.config),
                 'data':json.loads(self.data.to_json(orient='records')),'history':self.history,
                 'round_target':self.round_target, 'dataset_kind':self.dataset_kind}
        tmp=target.with_suffix(target.suffix+'.tmp')
        tmp.write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
        tmp.replace(target)

    @classmethod
    def load(cls,path):
        payload=json.loads(Path(path).read_text(encoding='utf-8'))
        if payload.get('format_version') not in (1,2,3): raise ValueError('不支持的会话版本。')
        model=cls(pd.DataFrame(payload['data']),Config(**payload['config']))
        for r in payload['history']: model.record(r['a'],r['b'],r['choice'])
        model.round_target=int(payload.get('round_target',0))
        model.dataset_kind=payload.get('dataset_kind','user')
        return model
