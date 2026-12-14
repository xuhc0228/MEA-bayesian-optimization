"""Jupyter / Colab widget UI. All labels and model state remain in local files."""
from pathlib import Path
from datetime import datetime, timezone
import io
import html
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import ipywidgets as W
from IPython.display import display, clear_output, FileLink
from preference import PreferenceLearner, Config, demo_data, CURRENTS, A_COLS, H_COLS


def uploaded(widget):
    value=widget.value
    if not value: raise ValueError('请先选择文件。')
    item=next(iter(value.values())) if isinstance(value,dict) else value[0]
    return bytes(item['content'])


class PreferenceApp:
    def __init__(self, frame=None, directory='preference_session_v2', config=None, csv_path=None):
        self.directory=Path(directory); self.directory.mkdir(parents=True,exist_ok=True)
        session_path=self.directory/'session.json'
        if frame is None and csv_path is None and session_path.exists():
            self.model=PreferenceLearner.load(session_path)
            self.is_demo=self.model.dataset_kind=='demo'
        else:
            if session_path.exists():
                stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')
                (self.directory/f'backup_{stamp}.json').write_bytes(session_path.read_bytes())
            if frame is None:
                path=Path(csv_path) if csv_path is not None else Path('training_profiles.csv')
                if csv_path is not None and not path.exists():
                    raise FileNotFoundError(f'未找到CSV: {path}')
                if not path.exists(): path=Path(__file__).with_name('training_profiles.csv')
                if path.exists(): frame=pd.read_csv(path,dtype={'experiment_id':str})
            self.model=PreferenceLearner(demo_data() if frame is None else frame,config or Config())
            self.is_demo=frame is None
            self.model.dataset_kind='demo' if self.is_demo else 'user'
        self.current=None
        self.status=W.HTML()
        self.progress=W.HTML()
        self.pair_view=W.Output()
        self.ranking=W.Output()
        self.downloads=W.Output()
        self.budget=W.BoundedIntText(value=5,min=1,max=1000,description='判断预算')
        self.threshold_fields={}
        for key,label in [('acetate_pass','乙酸达标 ≥'),('acetate_excellent','乙酸优秀 ≥'),
                          ('hydrogen_pass','H₂达标 ≤'),('hydrogen_excellent','H₂优秀 ≤')]:
            self.threshold_fields[key]=W.BoundedFloatText(
                value=getattr(self.model.config,key),min=0,max=100,step=1,
                description=label,style={'description_width':'100px'},layout=W.Layout(width='230px'))
        self.apply_thresholds=W.Button(description='应用门槛 / 重新训练',button_style='warning',layout=W.Layout(width='190px'))
        self.apply_thresholds.on_click(lambda _:self.safe(self.apply_config))
        self.train_upload=W.FileUpload(accept='.csv',multiple=False,description='选择训练CSV')
        self.test_upload=W.FileUpload(accept='.csv',multiple=False,description='选择测试CSV')
        self.restore_upload=W.FileUpload(accept='.json',multiple=False,description='选择会话JSON')
        self.a=W.Button(description='A 更好',button_style='success')
        self.b=W.Button(description='B 更好',button_style='info')
        self.tie=W.Button(description='两者相当')
        self.skip=W.Button(description='暂不判断 / 换一对')
        self.start=W.Button(description='开始 / 增加一轮判断',button_style='primary')
        self.start.on_click(lambda _:self.safe(self.start_round))
        for button,choice in [(self.a,'A'),(self.b,'B'),(self.tie,'tie'),(self.skip,'skip')]:
            button.on_click(lambda _,c=choice:self.safe(lambda:self.answer(c)))
        undo=W.Button(description='撤销上一次')
        undo.on_click(lambda _:self.safe(self.undo))
        load=W.Button(description='导入为新训练会话')
        load.on_click(lambda _:self.safe(self.import_training))
        append=W.Button(description='追加新样本 / 保留判断')
        append.on_click(lambda _:self.safe(self.append_training))
        restore=W.Button(description='恢复会话')
        restore.on_click(lambda _:self.safe(self.restore))
        test=W.Button(description='评分测试集')
        test.on_click(lambda _:self.safe(self.score_test))
        export=W.Button(description='保存并导出',button_style='warning')
        export.on_click(lambda _:self.safe(self.export))
        self.manual_a=W.Dropdown(options=self.model.ids,description='实验 A')
        self.manual_b=W.Dropdown(options=self.model.ids,value=self.model.ids[min(1,len(self.model.ids)-1)],description='实验 B')
        manual=W.Button(description='比较指定样本')
        manual.on_click(lambda _:self.safe(self.manual_pair))
        more=W.Accordion(children=[W.VBox([W.HTML('指定比较也计入判断预算。规则冲突会保留供检查，但不会进入训练。'),self.manual_a,self.manual_b,manual])])
        more.set_title(0,'可选：指定实验比较 / 检查规则')
        self.widget=W.VBox([
            W.HTML('<div style="background:#12303c;color:white;padding:20px;border-radius:12px"><small>ACTIVE PREFERENCE LEARNING</small><h2>电化学 · 人工偏好训练台</h2><p>按每个工况离达标/优秀线的距离连续打分；用有限判断学习分数接近时的取舍。</p></div>'),
            W.HTML('<b>数据格式示例（FE单位：%）</b><pre style="overflow:auto">experiment_id,acetate_100,acetate_200,acetate_300,acetate_400,hydrogen_100,hydrogen_200,hydrogen_300,hydrogen_400\nEXAMPLE,20,25,30,35,18,15,12,10</pre><p>示例仅展示格式。每行一个四工况向量；25表示25%。保留的来源等额外列可直接导入，无需删除。氢气四列可以全部省略，此时H₂门槛不参与判定。</p>'),
            W.HBox([self.train_upload,load,append],layout=W.Layout(flex_flow='row wrap')),
            W.HBox([self.restore_upload,restore]),
            W.HTML('<h3>工况门槛（%）</h3><p>同一工况必须同时满足乙酸下限和H₂上限。优秀工况也计入达标数。默认20/30和20/10仅为可修改的起点，并非已确认的科研标准。</p>'),
            W.HBox([self.threshold_fields['acetate_pass'],self.threshold_fields['acetate_excellent']],layout=W.Layout(flex_flow='row wrap')),
            W.HBox([self.threshold_fields['hydrogen_pass'],self.threshold_fields['hydrogen_excellent'],self.apply_thresholds],layout=W.Layout(flex_flow='row wrap')),
            W.HTML('修改后点击“应用门槛 / 重新训练”；旧判断自动备份，新会话重新学习。导入新CSV时使用框中门槛。'),
            W.HBox([self.budget,self.start,undo,export]),self.progress,self.status,self.pair_view,
            W.HBox([self.a,self.b,self.tie,self.skip]),more,
            W.HTML('<h3>全量排名</h3><p>每个工况按离门槛的距离得 0–2 级进度（0→1 接近达标，1→2 接近优秀；乙酸和 H₂ 取较差者）。达标工况记 1 分，优秀工况记 5 分，中间线性插值，四个工况相加为基础分；人工判断最多再调整 0.9 分。分数是偏好尺度，不是 FE 或准确率。</p>'),self.ranking,
            W.HTML('<h3>新实验评分</h3><p>测试集必须已有实测或预测的四工况FE。仅有膜/浓度等条件时，需要后续的性能预测模型。</p>'),
            W.HBox([self.test_upload,test]),self.downloads])
        self.render('当前为合成演示数据，请导入自己的CSV。' if self.is_demo else '数据已导入。')

    def safe(self,action):
        try: action()
        except Exception as error:
            self.status.value='<p style="color:#b42318">'+html.escape(str(error))+'</p>'

    def count(self):
        return sum(r['choice']!='skip' for r in self.model.history)

    def save(self):
        self.model.save(self.directory/'session.json')
        self.model.score().to_csv(self.directory/'training_scores.csv',index=False)

    def backup(self):
        stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f')
        self.model.save(self.directory/f'backup_{stamp}.json')

    def input_config(self):
        return Config(**{key:float(field.value) for key,field in self.threshold_fields.items()},
                      regularization=self.model.config.regularization,seed=self.model.config.seed)

    def sync_config(self):
        for key,field in self.threshold_fields.items(): field.value=getattr(self.model.config,key)

    def require_applied_config(self):
        if self.input_config()!=self.model.config:
            raise ValueError('门槛尚未应用，请先点击“应用门槛 / 重新训练”。')

    def apply_config(self):
        config=self.input_config()
        if config==self.model.config:
            self.render('门槛与当前会话一致，无需重置。'); return
        candidate=PreferenceLearner(self.model.data,config)
        candidate.dataset_kind=self.model.dataset_kind
        self.backup(); self.model=candidate; self.current=None
        self.render('四个门槛已生效，原判断已备份。请设定预算，开始新一轮学习。')

    def start_round(self):
        self.require_applied_config()
        if self.model.round_target>self.count():
            raise ValueError('当前预算尚未完成，请先完成本轮。')
        self.model.round_target=self.count()+int(self.budget.value)
        self.current=None
        self.render('每次回答后重新拟合，再挑下一对；跳过不消耗判断预算。')

    def answer(self,choice):
        self.require_applied_config()
        if self.current is None or self.count()>=self.model.round_target:
            raise ValueError('请先开始一轮判断。')
        result=self.model.record(self.current['a'],self.current['b'],choice)
        self.current=None
        message=('与已固定的规则冲突：已记录，未用于拟合。可撤销并检查门槛/规则。'
                 if result['rule_conflict'] else '已保存。模型已更新。' if result['used'] else '已记录；规则确定的比较不用于拟合。')
        self.render(message)

    def undo(self):
        self.model.undo(); self.current=None; self.render('已撤销上一次操作。')

    def import_training(self):
        frame=pd.read_csv(io.BytesIO(uploaded(self.train_upload)),dtype={'experiment_id':str})
        candidate=PreferenceLearner(frame,self.input_config())
        self.backup(); self.model=candidate; self.current=None; self.is_demo=False
        self.model.dataset_kind='user'
        self.update_options(); self.render('新训练集已导入；原会话已备份。')

    def append_training(self):
        if self.is_demo:
            raise ValueError('请先将真实数据导入新会话，不要向合成演示数据追加真实实验。')
        self.require_applied_config()
        frame=pd.read_csv(io.BytesIO(uploaded(self.train_upload)),dtype={'experiment_id':str})
        candidate=self.model.with_appended_data(frame)
        self.backup(); self.model=candidate; self.current=None
        self.update_options(); self.render('已追加新实验，保留原数据和人工判断。重复ID沿用原记录。')

    def restore(self):
        raw=uploaded(self.restore_upload)
        temp=self.directory/'restore_input.json'; temp.write_bytes(raw)
        candidate=PreferenceLearner.load(temp)
        self.backup(); self.model=candidate; self.sync_config()
        self.current=None; self.is_demo=candidate.dataset_kind=='demo'
        self.update_options(); self.render('已恢复数据、人工判断、预算和评分模型。')

    def update_options(self):
        self.manual_a.options=self.model.ids; self.manual_b.options=self.model.ids
        self.manual_b.value=self.model.ids[min(1,len(self.model.ids)-1)]

    def manual_pair(self):
        self.require_applied_config()
        a,b=self.manual_a.value,self.manual_b.value
        if a==b: raise ValueError('请选择不同实验。')
        if self.count()>=self.model.round_target: raise ValueError('请先开始一轮判断。')
        if any({r['a'],r['b']}=={a,b} for r in self.model.history):
            raise ValueError('该对已经记录；请撤销后再修改，或比较其他样本。')
        self.current=dict(a=a,b=b,reason='手动指定。若判断与硬规则冲突，仅记录冲突，不修改硬规则。')
        self.render('已选择指定实验。')

    def plot_pair(self,rows,id_a,id_b):
        """Stacked FE bars for profiles A and B, one bar per current density."""
        c=self.model.config
        acetate_color,h2_color,edge='#111111','#70B3D7','#444444'
        fig,axes=plt.subplots(1,2,figsize=(11,4.2),sharey=True)
        fig.subplots_adjust(left=.07,right=.99,bottom=.16,top=.80,wspace=.08)
        x=np.arange(len(CURRENTS))
        common=dict(width=.62,edgecolor=edge,linewidth=.65,zorder=3)
        for ax,label,ident in zip(axes,['A','B'],[id_a,id_b]):
            row=rows.loc[ident]
            acetate=row[A_COLS].to_numpy(float)
            hydrogen=row[H_COLS].to_numpy(float) if self.model.has_h else np.zeros(len(CURRENTS))
            # Acetate sits at the bottom so the acetate threshold lines read directly off the bars.
            ax.bar(x,acetate,color=acetate_color,label='Acetate',**common)
            if self.model.has_h:
                ax.bar(x,hydrogen,bottom=acetate,color=h2_color,label=r'H$_2$',**common)
            ax.axhline(c.acetate_pass,color='#555555',linestyle=':',linewidth=1,zorder=4,label='Acetate qualified')
            ax.axhline(c.acetate_excellent,color='#555555',linestyle='--',linewidth=1,zorder=4,label='Acetate excellent')
            # Mark each current density: both acetate and H2 criteria must hold at the same current.
            for i in range(len(CURRENTS)):
                h2_ok_exc=(not self.model.has_h) or hydrogen[i]<=c.hydrogen_excellent
                h2_ok_pass=(not self.model.has_h) or hydrogen[i]<=c.hydrogen_pass
                if acetate[i]>=c.acetate_excellent and h2_ok_exc: tag,color='Excellent','#1a7f37'
                elif acetate[i]>=c.acetate_pass and h2_ok_pass: tag,color='Qualified','#9a6700'
                else: tag,color='',None
                top=acetate[i]+hydrogen[i]
                if tag: ax.text(x[i],top+1.5,tag,ha='center',va='bottom',fontsize=10,color=color,fontweight='bold')
                ax.text(x[i],acetate[i]/2,f'{acetate[i]:.1f}',ha='center',va='center',fontsize=9,
                        color='white' if acetate[i]>=8 else 'none',zorder=5)
            ax.set_title(f'{label} · {ident}',loc='left',fontsize=13,pad=10)
            ax.set_ylim(0,110); ax.set_xlim(-.7,len(CURRENTS)-.3)
            ax.set_yticks(np.arange(0,101,20))
            ax.set_xticks(x,[str(v) for v in CURRENTS])
            ax.set_xlabel(r'Current density (mA cm$^{-2}$)',labelpad=8)
            ax.tick_params(axis='x',length=0,pad=6)
            ax.yaxis.grid(True,color='#E7E7E7',linewidth=.75,zorder=0)
            for spine in ('top','right'): ax.spines[spine].set_visible(False)
        axes[0].set_ylabel('Faradaic efficiency (%)',labelpad=8)
        handles,labels=axes[0].get_legend_handles_labels()
        # Show product bars before the threshold lines in the legend.
        order=sorted(range(len(labels)),key=lambda k:'Acetate ' in labels[k])
        handles,labels=[handles[k] for k in order],[labels[k] for k in order]
        fig.legend(handles,labels,loc='upper right',ncol=len(labels),frameon=False,fontsize=10,handlelength=1.6)
        if self.model.has_h:
            fig.text(.07,.955,f'H$_2$ limits: qualified ≤ {c.hydrogen_pass:g}%, excellent ≤ {c.hydrogen_excellent:g}%',
                     fontsize=9.5,color='#555555',va='top')
        return fig

    def render(self,message=''):
        done=self.count(); active=done<self.model.round_target
        if active and self.current is None: self.current=self.model.next_pair()
        if not active: self.current=None
        conflicts=sum(r['rule_conflict'] for r in self.model.history)
        mode='合成演示' if self.is_demo else '用户数据'
        c=self.model.config
        threshold_text=(f'达标：乙酸≥{c.acetate_pass:g}%，H₂≤{c.hydrogen_pass:g}%；'
                        f'优秀：乙酸≥{c.acetate_excellent:g}%，H₂≤{c.hydrogen_excellent:g}%')
        if not self.model.has_h: threshold_text+='（未提供H₂数据，仅乙酸门槛生效）'
        self.progress.value=(f'<p><b>{mode}</b> · {len(self.model.data)}组实验 · {threshold_text} · '
                             f'判断进度 {done}/{self.model.round_target} · 实际训练标签 {self.model.used_labels} · 规则冲突 {conflicts}<br>'
                             f'<small>{self.model.pool_note}。人工反馈少时，基础分接近的样本之间的排名主要依赖初始先验。</small></p>')
        self.status.value='<p>'+html.escape(message)+'</p>'
        for button in (self.a,self.b,self.tie,self.skip): button.disabled=self.current is None
        with self.pair_view:
            clear_output(wait=True)
            if self.current is None:
                if active:
                    display(W.HTML('<b>当前候选池没有尚未比较的可学习取舍。</b>不强行消耗预算；可导入更多数据或检查规则。'))
                    # End unused budget, allowing a new round after future data changes.
                    self.model.round_target=done
                else:
                    display(W.HTML('<b>本轮尚未开始或已完成。</b>可导出结果，或设置下一轮预算。'))
            else:
                pair=self.current
                display(W.HTML('<p>'+html.escape(pair['reason'])+'</p>'))
                rows=self.model.data.set_index('experiment_id').loc[[pair['a'],pair['b']]]
                fig=self.plot_pair(rows,pair['a'],pair['b'])
                display(fig); plt.close(fig)
                display(rows)
        with self.ranking:
            clear_output(wait=True)
            table=self.model.score()
            columns=['experiment_id','excellent_count','qualified_count','base_score','preference_score','human_labels_used']
            display(table[columns].head(30).round(3))
            if len(table)>30: display(W.HTML(f'显示前30条；导出包含全部{len(table)}条。'))
        self.save()

    def score_test(self):
        frame=pd.read_csv(io.BytesIO(uploaded(self.test_upload)),dtype={'experiment_id':str})
        scored=self.model.score(frame)
        path=self.directory/'test_scores.csv'; scored.to_csv(path,index=False)
        with self.downloads:
            clear_output(wait=True); display(scored.round(3)); display(FileLink(str(path)))
            display(W.HTML('nearest_training_distance仅表示特征距离，不是可信概率。测试数据未加入训练。'))

    def export(self):
        self.save()
        pd.DataFrame(self.model.history).to_csv(self.directory/'judgments.csv',index=False)
        pd.DataFrame({'feature':self.model.feature_names,'weight':self.model.weights}).to_csv(self.directory/'model_weights.csv',index=False)
        import zipfile
        path=self.directory/'preference_export.zip'
        with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as archive:
            for name in ('session.json','training_scores.csv','judgments.csv','model_weights.csv'):
                archive.write(self.directory/name,arcname=name)
        with self.downloads:
            clear_output(wait=True); display(FileLink(str(path)))
            display(W.HTML('会话JSON包含实验数据和人工判断，请妥善保存。Colab运行结束前请下载。'))
        try:
            from google.colab import files
            files.download(str(path))
        except ImportError:
            pass

    def display(self):
        display(self.widget)
        return self
