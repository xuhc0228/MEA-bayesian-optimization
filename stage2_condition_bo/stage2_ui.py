"""Jupyter / Colab widget UI for stage-2 condition optimization."""
from pathlib import Path
import html
import io
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import ipywidgets as W
from IPython.display import display, clear_output

from preference import A_COLS, H_COLS
from condition_bo import BOSettings, COND_COLS, as_bool, load_all, pareto_mask

STATUS_COLORS = {'untested': '#B8B8B8', 'S only': '#70B3D7', 'T only': '#C9A227', 'S+T measured': '#111111'}
NEW_RESULT_COLUMNS = COND_COLS + A_COLS + H_COLS + ['stability_h', 'stability_censored']


def _uploaded(widget):
    value = widget.value
    if not value:
        return None
    item = next(iter(value.values())) if isinstance(value, dict) else value[0]
    return bytes(item['content'])


def _style(ax):
    ax.yaxis.grid(True, color='#E7E7E7', linewidth=.75, zorder=0)
    for spine in ('top', 'right'):
        ax.spines[spine].set_visible(False)


class Stage2App:
    def __init__(self, data_dir='.', session_path='preference_session_v2/session.json'):
        self.data_dir = Path(data_dir)
        self.session_path = Path(session_path)
        self.iteration = 0
        self.added = []          # rows added through the UI, kept for export
        self.last_suggestions = None

        self.session_upload = W.FileUpload(accept='.json', multiple=False, description='上传第一部分 session.json')
        self.weight = W.FloatSlider(value=.5, min=0, max=1, step=.05, description='选择性权重 w',
                                    style={'description_width': 'initial'}, layout=W.Layout(width='340px'))
        self.metric = W.Dropdown(options=[('乙酸保持时间', 'retention'), ('测试最长时间', 'max_time')],
                                 value='retention', description='稳定性指标')
        self.retention = W.BoundedFloatText(value=80, min=1, max=99, step=5, description='保持比例 (%)',
                                            style={'description_width': 'initial'}, layout=W.Layout(width='180px'))
        self.model_s = W.Dropdown(options=[('GP', 'gp'), ('加性模型', 'additive')], value='gp',
                                  description='S 的模型', style={'description_width': 'initial'})
        self.model_t = W.Dropdown(options=[('加性模型', 'additive'), ('GP', 'gp')], value='additive',
                                  description='T 的模型', style={'description_width': 'initial'})
        self.reload_btn = W.Button(description='载入 / 应用设置', button_style='primary')
        self.suggest_btn = W.Button(description='Suggest 3', button_style='success')
        self.results_upload = W.FileUpload(accept='.csv', multiple=False, description='选择新结果 CSV')
        self.add_btn = W.Button(description='Add results')
        self.export_btn = W.Button(description='导出结果', button_style='warning')
        self.status = W.HTML()
        self.summary = W.Output()
        self.plots = W.Output()
        self.table = W.Output()
        self.validation_upload = W.FileUpload(accept='.csv', multiple=False, description='选择验证 CSV')
        self.validate_btn = W.Button(description='预测并对比', button_style='info')
        self.loo_btn = W.Button(description='留一法检验现有数据')
        self.validation_out = W.Output()

        self.reload_btn.on_click(lambda _: self.safe(self.reload))
        self.suggest_btn.on_click(lambda _: self.safe(self.suggest))
        self.add_btn.on_click(lambda _: self.safe(self.add_results))
        self.export_btn.on_click(lambda _: self.safe(self.export))
        self.validate_btn.on_click(lambda _: self.safe(self.validate))
        self.loo_btn.on_click(lambda _: self.safe(self.leave_one_out))

        template = ','.join(NEW_RESULT_COLUMNS)
        self.widget = W.VBox([
            W.HTML('<div style="background:#12303c;color:white;padding:18px;border-radius:12px">'
                   '<small>STAGE 2 · CONDITION OPTIMIZATION</small><h2 style="margin:4px 0">电解条件贝叶斯优化</h2>'
                   '<p style="margin:0">目标 1：第一部分的选择性评分 S；目标 2：200 mA/cm² 稳定时间 T。膜是类别变量；温度和 KOH 浓度在实测范围内连续取值。</p></div>'),
            W.HTML('<b>1. 评分来源</b>：上传第一部分导出的 session.json（含你的人工判断）；不上传则使用默认门槛 + 先验评分。'),
            W.HBox([self.session_upload]),
            W.HTML('<b>2. 目标设置</b>：效用 u = w·S/100 + (1−w)·log(1+T)/log(1+1000 h)。'
                   '保持时间 = 乙酸 FE 首次低于“历史最高值 × 保持比例”的时间；从未低于则记为测试结束时间（截尾，只是下限）。'),
            W.HBox([self.weight, self.metric, self.retention]),
            W.HTML('<small>GP：条件越接近结果越接近，不做额外假设，不会把一种膜或一个温度上的规律套到别处。'
                   '加性模型：每种膜有自己的基线，温度和 KOH 的影响（二次曲线）对所有膜相同；参数少，小数据更稳，但假设不对时会错。'
                   '默认 S 用 GP、T 用加性模型。改完点“载入 / 应用设置”。</small>'),
            W.HBox([self.model_s, self.model_t, self.reload_btn]),
            W.HTML('<b>3. 推荐与更新</b>'),
            W.HBox([self.suggest_btn, self.results_upload, self.add_btn, self.export_btn]),
            W.HTML(f'<small>新结果 CSV 列：<code>{html.escape(template)}</code>。'
                   'FE 用百分数；只测了 FE 就把 stability 两列留空，只测了稳定性就把 FE 八列留空。'
                   '膜必须是已有的种类，温度和 KOH 必须在实测范围内（可以取中间值）。</small>'),
            self.status, self.summary, self.plots, self.table,
            W.HTML('<b>4. 验证</b>：上传另一批已测数据（格式同新结果 CSV，可另加 <code>label</code> 列；'
                   '条件可以不在候选网格内）。模型只用当前训练数据预测这些条件，再和实测值对比，'
                   '<b>不会把它们加入训练</b>。留一法：轮流藏起一个现有数据点，看模型能否预测回来。'),
            W.HBox([self.validation_upload, self.validate_btn, self.loo_btn]),
            self.validation_out,
        ])
        self.reload()

    # ------------------------------------------------------------ helpers
    def safe(self, action):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                action()
        except Exception as error:
            self.status.value = '<p style="color:#b42318">' + html.escape(str(error)) + '</p>'

    def settings(self):
        return BOSettings(weight_selectivity=float(self.weight.value), stability_metric=self.metric.value,
                          retention=float(self.retention.value) / 100,
                          model_selectivity=self.model_s.value, model_stability=self.model_t.value)

    def reload(self):
        raw = _uploaded(self.session_upload)
        if raw is not None:
            self.session_path.parent.mkdir(parents=True, exist_ok=True)
            self.session_path.write_bytes(raw)
        self.bo, self.learner, self.note = load_all(self.data_dir, self.session_path, self.settings())
        # Re-apply rows added earlier in this session so a settings change does not lose them.
        for new_s, new_t in self.added:
            self.bo.add_results(*self._rescore(new_s, new_t))
        name = {'additive': '加性模型', 'gp': 'GP'}
        st = self.bo.settings
        self.status.value = (f'<p>已载入。评分来源：{html.escape(self.note)}。'
                             f'S 用 {name[st.model_selectivity]}，T 用 {name[st.model_stability]}。</p>')
        self.render()

    def _rescore(self, new_s, new_t):
        s = None
        if new_s is not None and len(new_s):
            scored = self.learner.score(new_s[['experiment_id'] + A_COLS + (H_COLS if self.learner.has_h else [])])
            s = new_s[['experiment_id'] + COND_COLS].merge(scored[['experiment_id', 'preference_score']], on='experiment_id')
            s = s.rename(columns={'preference_score': 'S'})[COND_COLS + ['S']]
        return s, new_t

    # ------------------------------------------------------------ actions
    def suggest(self):
        top, table = self.bo.suggest(3)
        self.iteration += 1
        self.last_suggestions, self.last_table = top, table
        self.status.value = f'<p>第 {self.iteration} 次推荐完成。按表中“下一步测量”去做实验，再用 Add results 导入。</p>'
        self.render()

    def add_results(self):
        raw = _uploaded(self.results_upload)
        if raw is None:
            raise ValueError('请先选择新结果 CSV。')
        f = pd.read_csv(io.BytesIO(raw))
        missing = set(COND_COLS) - set(f.columns)
        if missing:
            raise ValueError('缺少条件列：' + ', '.join(sorted(missing)))
        f['temperature_C'] = f['temperature_C'].astype(float)
        f['KOH_M'] = f['KOH_M'].astype(float)
        f['experiment_id'] = [f'NEW-{len(self.added)}-{i}' for i in range(len(f))]
        fe_cols = [c for c in A_COLS + H_COLS if c in f.columns]
        has_fe = f[fe_cols].notna().all(axis=1) if fe_cols else pd.Series(False, index=f.index)
        new_s = f[has_fe] if has_fe.any() else None
        new_t = None
        if 'stability_h' in f.columns and f['stability_h'].notna().any():
            t = f[f['stability_h'].notna()]
            censored = t['stability_censored'] if 'stability_censored' in t else False
            new_t = t[COND_COLS].assign(T_h=t['stability_h'].astype(float),
                                        T_censored=as_bool(pd.Series(censored, index=t.index)),
                                        run_ids='manual')
        if new_s is None and new_t is None:
            raise ValueError('CSV 中没有完整的 FE 八列，也没有 stability_h。')
        self.bo.add_results(*self._rescore(new_s, new_t))
        self.added.append((new_s, new_t))
        n_s = 0 if new_s is None else len(new_s)
        n_t = 0 if new_t is None else len(new_t)
        self.status.value = f'<p>已加入 {n_s} 条 FE 评分、{n_t} 条稳定性结果。点击 Suggest 3 继续。</p>'
        self.last_suggestions = None
        self.render()

    def _measured_from_csv(self, raw):
        """Parse a results CSV into COND_COLS + S_actual / T_actual_h / T_actual_censored (+ label)."""
        f = pd.read_csv(io.BytesIO(raw))
        missing = set(COND_COLS) - set(f.columns)
        if missing:
            raise ValueError('缺少条件列：' + ', '.join(sorted(missing)))
        f['temperature_C'] = f['temperature_C'].astype(float)
        f['KOH_M'] = f['KOH_M'].astype(float)
        f['experiment_id'] = [f'VAL-{i}' for i in range(len(f))]
        need = A_COLS + (H_COLS if self.learner.has_h else [])
        f['S_actual'] = np.nan
        if set(need) <= set(f.columns):
            full = f[need].notna().all(axis=1)
            if full.any():
                scored = self.learner.score(f.loc[full, ['experiment_id'] + need]).set_index('experiment_id')
                f.loc[full, 'S_actual'] = f.loc[full, 'experiment_id'].map(scored['preference_score'])
        f['T_actual_h'] = f['stability_h'].astype(float) if 'stability_h' in f else np.nan
        f['T_actual_censored'] = as_bool(f['stability_censored']) if 'stability_censored' in f else False
        if f['S_actual'].isna().all() and f['T_actual_h'].isna().all():
            raise ValueError('CSV 中没有完整的 FE 列，也没有 stability_h，无法对比。')
        if 'label' not in f:
            f['label'] = [f"{m} · {t:g}°C · {k:g} M" for m, t, k in zip(f.membrane, f.temperature_C, f.KOH_M)]
        return f

    def validate(self):
        raw = _uploaded(self.validation_upload)
        if raw is None:
            raise ValueError('请先选择验证 CSV。')
        measured = self._measured_from_csv(raw)
        table, metrics = self.bo.validate(measured)
        table['label'] = measured['label'].to_numpy()
        self.show_validation(table, metrics, f'外部验证：{len(table)} 个条件（未加入训练）')

    def leave_one_out(self):
        table, metrics = self.bo.leave_one_out()
        table['label'] = [f"{m} · {t:g}°C · {k:g} M" for m, t, k in
                          zip(table.membrane, table.temperature_C, table.KOH_M)]
        self.show_validation(table, metrics, '留一法：每次藏起一个现有数据点')

    def show_validation(self, table, metrics, title):
        lines = []
        if 'S' in metrics:
            m = metrics['S']
            split = ''
            if m['n_seen_membrane'] < m['n']:
                seen = '—' if np.isnan(m['MAE_seen_membrane']) else f"{m['MAE_seen_membrane']:.1f}"
                split = (f"（训练中见过这种膜：{seen} 分，共 {m['n_seen_membrane']} 个；"
                         f"没见过的膜：{m['MAE_new_membrane']:.1f} 分，模型只能给平均值）")
            lines.append(f"S（{m['n']} 个）：平均误差 {m['MAE']:.1f} 分{split}，偏差 {m['bias']:+.1f}，"
                         f"排名相关 ρ = {m['spearman']:.2f}，实测落在 ±2σ 内 {m['within_2sd']:.0%}")
        if 'T' in metrics:
            m = metrics['T']
            fold = '—' if np.isnan(m['median_fold_error']) else f"{m['median_fold_error']:.1f} 倍"
            lines.append(f"T（{m['n']} 个，其中截尾 {m['n_censored']}）：中位误差 {fold}，"
                         f"排名相关 ρ = {m['spearman']:.2f}，截尾数据与预测不矛盾 "
                         f"{'—' if np.isnan(m['censored_consistent']) else format(m['censored_consistent'], '.0%')}")
        with self.validation_out:
            clear_output(wait=True)
            display(W.HTML(f'<h3>{html.escape(title)}</h3><p>' + '<br>'.join(html.escape(x) for x in lines) +
                           '</p><small>ρ 接近 1：模型排对了好坏顺序；接近 0 或为负：没有预测能力。'
                           '“倍”是预测与实测相差的倍数（1.0 = 完全一致）。</small>'))
            fig = self.validation_figure(table)
            display(fig); plt.close(fig)
            cols = ['label', 'S_actual', 'S_pred', 'S_std', 'T_actual_h', 'T_actual_censored', 'T_pred_h',
                    'T_low_h', 'T_high_h', 'unknown_membrane', 'outside_range']
            display(table[[c for c in cols if c in table]].round(2))
        table.to_csv('validation_results.csv', index=False)

    def validation_figure(self, table):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
        fig.subplots_adjust(left=.08, right=.98, bottom=.14, top=.9, wspace=.3)
        s = table[table['S_actual'].notna()]
        if len(s):
            ax1.errorbar(s['S_actual'], s['S_pred'], yerr=s['S_std'], fmt='o', color='#111111',
                         ecolor='#888888', capsize=3, zorder=3)
            lim = [0, max(100, s['S_actual'].max(), (s['S_pred'] + s['S_std']).max()) * 1.02]
            ax1.plot(lim, lim, '--', color='#793CB2', linewidth=1, label='perfect prediction')
            ax1.set_xlim(lim); ax1.set_ylim(lim); ax1.legend(frameon=False, fontsize=9)
        ax1.set_xlabel('Measured S'); ax1.set_ylabel('Predicted S (± 1 sd)')
        ax1.set_title('Selectivity score', loc='left', fontsize=11)
        t = table[table['T_actual_h'].notna()]
        if len(t):
            cens = pd.Series(as_bool(t['T_actual_censored']), index=t.index)
            yerr = [t['T_pred_h'] - t['T_low_h'], t['T_high_h'] - t['T_pred_h']]
            ax2.errorbar(t['T_actual_h'], t['T_pred_h'], yerr=yerr, fmt='none', ecolor='#888888', capsize=3)
            ax2.scatter(t.loc[~cens, 'T_actual_h'], t.loc[~cens, 'T_pred_h'], color='#111111', zorder=3, label='failed')
            ax2.scatter(t.loc[cens, 'T_actual_h'], t.loc[cens, 'T_pred_h'], marker='>', s=70, color='#70B3D7',
                        edgecolor='#444444', zorder=3, label='censored (true T ≥ measured)')
            lo = max(1, min(t['T_actual_h'].min(), t['T_low_h'].min()) * .7)
            hi = max(t['T_actual_h'].max(), t['T_high_h'].max()) * 1.4
            ax2.plot([lo, hi], [lo, hi], '--', color='#793CB2', linewidth=1)
            ax2.set_xscale('log'); ax2.set_yscale('log'); ax2.set_xlim(lo, hi); ax2.set_ylim(lo, hi)
            for axis in (ax2.xaxis, ax2.yaxis):
                axis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:g}'))
                axis.set_minor_formatter(plt.NullFormatter())
            ax2.legend(frameon=False, fontsize=9, loc='upper left')
        ax2.set_xlabel('Measured T (h)'); ax2.set_ylabel('Predicted T (h, ± 1 sd)')
        ax2.set_title('Stability time', loc='left', fontsize=11)
        for ax in (ax1, ax2):
            _style(ax)
        return fig

    def export(self):
        out = Path('stage2_results'); out.mkdir(exist_ok=True)
        self.bo.selectivity.to_csv(out / 'selectivity_S.csv', index=False)
        self.bo.stability.to_csv(out / 'stability_T.csv', index=False)
        _, table = self.bo.suggest(3)
        table.to_csv(out / 'all_candidates_predictions.csv', index=False)
        if self.last_suggestions is not None:
            self.last_suggestions.to_csv(out / 'suggestions.csv', index=False)
        self.status.value = f'<p>已导出到 {html.escape(str(out.resolve()))}/。Colab 关闭前请下载。</p>'
        try:
            from google.colab import files
            import shutil
            files.download(shutil.make_archive('stage2_results', 'zip', out))
        except ImportError:
            pass

    # ------------------------------------------------------------ display
    def render(self):
        bo = self.bo
        best, both = bo.best_observed_utility()
        with self.summary:
            clear_output(wait=True)
            display(W.HTML(f'<p>候选条件 {len(bo.candidates)} 个 · 有 S 的条件 {len(bo.selectivity)} 个 · '
                           f'有 T 的条件 {len(bo.stability)} 个 · 两者都有 {len(both)} 个 · '
                           f'当前最佳实测效用 {best:.3f} · 推荐轮次 {self.iteration}</p>'))
        with self.plots:
            clear_output(wait=True)
            fig = self.figure(both)
            display(fig); plt.close(fig)
        with self.table:
            clear_output(wait=True)
            if self.last_suggestions is not None:
                cols = COND_COLS + ['status', 'next_measurement', 'S_mean', 'S_std', 'T_pred_h', 'EI']
                t = self.last_suggestions[cols].rename(columns={
                    'S_mean': 'S 预测', 'S_std': 'S 标准差', 'T_pred_h': 'T 预测 (h)', 'next_measurement': '下一步测量'})
                display(W.HTML('<h3>推荐的 3 个条件</h3>'))
                t = t.round(3).assign(EI=t['EI'].map('{:.2e}'.format))
                display(t)
            display(W.HTML('<h3>已测数据</h3><small>T_censored=True 表示测试结束时还没失效，T 只是下限。</small>'))
            merged = bo.selectivity.drop(columns=['profile_ids'], errors='ignore').merge(
                bo.stability.drop(columns=['run_ids'], errors='ignore'), on=COND_COLS, how='outer')
            display(merged.sort_values(COND_COLS).round(2).reset_index(drop=True))

    def figure(self, both):
        bo = self.bo
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={'width_ratios': [1, 1.25]})
        fig.subplots_adjust(left=.07, right=.98, bottom=.2, top=.88, wspace=.35)

        # Left: measured conditions in objective space, Pareto front highlighted.
        if len(both):
            mask = pareto_mask(both['S'], both['T_h'])
            for (_, r), on_front in zip(both.iterrows(), mask):
                marker = '>' if r['T_censored'] else 'o'
                ax1.scatter(r['S'], r['T_h'], s=90, marker=marker, zorder=3,
                            color='#111111' if on_front else '#B8B8B8', edgecolor='#444444')
                ax1.annotate(f"{r['membrane']}\n{r['temperature_C']:g}°C, {r['KOH_M']:g} M",
                             (r['S'], r['T_h']), textcoords='offset points', xytext=(7, 4), fontsize=8)
            front = both[mask].sort_values('S')
            ax1.step(front['S'], front['T_h'], where='post', color='#111111', linewidth=1, zorder=2)
        if self.last_suggestions is not None:
            s = self.last_suggestions
            ax1.errorbar(s['S_mean'], s['T_pred_h'], xerr=s['S_std'], fmt='*', color='#793CB2',
                         markersize=13, capsize=3, zorder=4, label='Suggested (predicted ± 1 sd in S)')
            for rank, (x, y) in enumerate(zip(s['S_mean'], s['T_pred_h']), start=1):
                ax1.annotate(f'#{rank}', (x, y), textcoords='offset points', xytext=(-4, 9),
                             fontsize=10, color='#793CB2', fontweight='bold')
            ax1.legend(frameon=False, fontsize=9, loc='lower right')
        ax1.set_yscale('log')
        ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:g}'))
        ax1.yaxis.set_minor_formatter(plt.NullFormatter())
        ax1.margins(x=.12, y=.15)
        ax1.set_xlabel('Selectivity score S')
        ax1.set_ylabel('Stability time T (h)')
        ax1.set_title('Measured conditions', loc='left', fontsize=11, pad=14)
        ax1.text(0, 1.01, 'black = Pareto front · ▶ = still running at end of test (lower bound)',
                 transform=ax1.transAxes, fontsize=8, color='#555555')
        _style(ax1)

        # Right: top candidates by Expected Improvement, colored by what is already measured.
        _, table = bo.suggest(3) if self.last_suggestions is None else (None, self.last_table)
        top = bo.diverse_top(table[table['status'] != 'S+T measured'], 10)[::-1]
        labels = [f"{m} · {t:g}°C · {k:g} M" for m, t, k in zip(top['membrane'], top['temperature_C'], top['KOH_M'])]
        ax2.barh(labels, top['EI'], color=[STATUS_COLORS[s] for s in top['status']],
                 edgecolor='#444444', linewidth=.65, zorder=3)
        ax2.set_xlabel('Expected improvement of utility')
        ax2.set_title('Top 10 candidates (kept apart from each other)', loc='left', fontsize=11, pad=14)
        ax2.xaxis.grid(True, color='#E7E7E7', linewidth=.75, zorder=0)
        for spine in ('top', 'right'):
            ax2.spines[spine].set_visible(False)
        ax2.tick_params(axis='y', labelsize=8.5)
        handles = [plt.Rectangle((0, 0), 1, 1, color=c, ec='#444444') for c in STATUS_COLORS.values()
                   if c != STATUS_COLORS['S+T measured']]
        ax2.legend(handles, ['untested', 'S measured, need T', 'T measured, need S'],
                   frameon=False, fontsize=8.5, loc='lower right')
        return fig

    def display(self):
        display(self.widget)
        return self
