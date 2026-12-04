"""Static scientific figures and offline report for lambda_search.py."""
from __future__ import annotations
import argparse
import base64
import csv
import html
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
if (ROOT / ".deps").exists():
    sys.path.insert(0, str(ROOT / ".deps"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAMES = {"sphere":"Sphere (30D)","ellipsoid":"Ellipsoid, condition 100 (30D)",
         "rosenbrock":"Rosenbrock (10D)","quartic":"Asymmetric quartic (30D)",
         "minibatch_regression":"Mini-batch regression (30D)","noisy_sphere":"Noisy sphere (30D)"}
CN = {"sphere":"球函数", "ellipsoid":"病态二次函数", "rosenbrock":"Rosenbrock", "quartic":"非对称四次函数",
      "minibatch_regression":"mini-batch 回归", "noisy_sphere":"带观测噪声的球函数"}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def fmt(x):
    v=float(x)
    if np.isnan(v): return "—"
    if np.isinf(v): return "∞"
    if v==0: return "0"
    if 0 <= v < 1e-16: return "<10⁻¹⁶"
    return f"{v:.3g}"


def value_cell(row):
    fail=int(row["failures"])
    return fmt(row["median_final_gap"])+(f"（{fail}/20 发散）" if fail else "")


def table(rows, columns):
    s='<div class="scroll"><table><thead><tr>'+''.join('<th>'+v+'</th>' for k,v in columns)+'</tr></thead><tbody>'
    for row in rows:
        s+='<tr>'+''.join('<td>'+str(row[k])+'</td>' for k,v in columns)+'</tr>'
    return s+'</tbody></table></div>'


def img(path, caption):
    return '<figure><img src="data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode()+'"><figcaption>'+caption+'</figcaption></figure>'


def panels():
    fig, axes=plt.subplots(3,2,figsize=(13,12))
    fig.subplots_adjust(left=.085,right=.98,bottom=.06,top=.85,hspace=.45,wspace=.25)
    return fig,axes


def curve(ax,x,data,label,color,band=False,linestyle='-'):
    loss=data['losses']
    rel=np.clip(loss/loss[0:1],1e-12,1e4)
    q1,med,q3=np.quantile(rel,[.25,.5,.75],axis=1)
    ax.plot(x,med,color=color,lw=1.7,label=label,ls=linestyle)
    if band: ax.fill_between(x,q1,q3,color=color,alpha=.1)


def format_axis(ax,title):
    ax.set(title=title,xlabel='Function evaluations (thousands)',ylabel='Objective gap / initial gap',yscale='log',ylim=(1e-12,2))
    ax.grid(alpha=.18)


def make_figures(out,config,selection,test,validation):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold'})
    x=np.arange(config['steps']+1)*2*config['pairs']/1000
    fig,axes=panels()
    settings=[('sigma_k1','lambda=1, adaptive sigma','#334155'),('square16_k1','k=1','#dc2626'),
              ('square16_k5','k=5','#a855f7'),('square16_k10','k=10','#059669'),('square16_k20','k=20','#d97706')]
    for ax,p in zip(axes.flat,config['problems']):
        for identifier,label,color in settings:
            curve(ax,x,test[p,identifier],label,color,band=identifier in ('square16_k1','square16_k10'))
        format_axis(ax,NAMES[p])
    h,l=axes.flat[0].get_legend_handles_labels()
    fig.legend(h,l,loc='upper center',bbox_to_anchor=(.5,.94),ncol=3,frameon=False)
    fig.suptitle('Update the Gaussian covariance every k iterations\nSquared positive cosine, lambda cap 16; 20 new test seeds',fontsize=15,y=.985)
    fig.savefig(out/'periodic_comparison.png',dpi=160)
    fig.savefig(out/'periodic_comparison.svg')
    plt.close(fig)

    fig,axes=panels()
    for ax,p in zip(axes.flat,config['problems']):
        chosen=selection['per_problem'][p]['lambda_winner']
        for identifier,label,color,style in [('isotropic','lambda=1, fixed sigma','#94a3b8','--'),
                                            ('sigma_k1','lambda=1, adaptive sigma','#2563eb','-'),
                                            ('square16_k1','Original adaptive, k=1','#dc2626','-'),
                                            ('square16_k10','Original adaptive, k=10','#d97706','-'),
                                            (chosen,'Policy selected on validation','#059669','-')]:
            curve(ax,x,test[p,identifier],label,color,band=identifier==chosen,linestyle=style)
        format_axis(ax,NAMES[p]+'\nSelected: '+chosen)
    h,l=axes.flat[0].get_legend_handles_labels()
    fig.legend(h,l,loc='upper center',bbox_to_anchor=(.5,.94),ncol=2,frameon=False)
    fig.suptitle('Lambda policy search: final held-out evaluation\nPolicy and learning rate chosen before the test seeds',fontsize=15,y=.985)
    fig.savefig(out/'selected_policies.png',dpi=160)
    plt.close(fig)

    rows=read_csv(out/'validation_summary.csv')
    by={(r['problem'],r['id']):r for r in rows}
    ids=[c['id'] for c in config['candidates']]
    matrix=np.array([[float(by[p,i]['final_score'])-float(by[p,'sigma_k1']['final_score']) for p in config['problems']] for i in ids])
    fig,ax=plt.subplots(figsize=(12,13))
    fig.subplots_adjust(left=.23,right=.91,bottom=.07,top=.91)
    visual=ax.imshow(matrix,cmap='RdBu_r',vmin=-2,vmax=2,aspect='auto')
    ax.set_xticks(range(6),['Sphere','Ellipsoid','Rosenbrock','Quartic','Regression','Noisy sphere'],rotation=25,ha='right')
    ax.set_yticks(range(len(ids)),ids)
    ax.tick_params(axis='y',labelsize=9)
    for i,identifier in enumerate(ids):
        for j,p in enumerate(config['problems']):
            failures=int(by[p,identifier]['failures'])
            label=f'{matrix[i,j]:+.1f}'+(f' !{failures}' if failures else '')
            ax.text(j,i,label,ha='center',va='center',fontsize=8,color='white' if abs(matrix[i,j])>1.3 else '#111827')
    fig.colorbar(visual,ax=ax,fraction=.035,pad=.03,label='Change in log10 final relative gap (lower is better)')
    fig.suptitle('All 29 candidates on the policy-selection seeds\nRelative to lambda=1 with adaptive sigma; !n means n/8 failures',fontsize=14,y=.98)
    fig.savefig(out/'validation_heatmap.png',dpi=160)
    plt.close(fig)

    fig,axes=plt.subplots(2,2,figsize=(12,8))
    fig.subplots_adjust(left=.08,right=.98,bottom=.08,top=.83,hspace=.35,wspace=.22)
    for ax,p in zip(axes.flat,['rosenbrock','quartic','minibatch_regression','noisy_sphere']):
        for identifier,label,color in [('square16_k1','Positive cosine, k=1','#dc2626'),
                                       ('square16_k10','Positive cosine, k=10','#059669'),
                                       ('axis16_k10','Axis cosine squared, k=10','#7c3aed')]:
            if (p,identifier) not in test:
                continue
            data=test[p,identifier]
            ax.plot(np.arange(config['steps']),np.nanmedian(data['lambda'],axis=1),label=label,color=color,lw=1.2)
        ax.set(title=NAMES[p],xlabel='Iteration',ylabel='Lambda',ylim=(1,16.5))
        ax.grid(alpha=.18)
    h,l=axes.flat[0].get_legend_handles_labels()
    fig.legend(h,l,loc='upper center',bbox_to_anchor=(.5,.93),ncol=3,frameon=False)
    fig.suptitle('Does a longer cosine lag avoid saturation?\nMedian lambda; comparing positive-cosine and axis-based rules',fontsize=14,y=.99)
    fig.savefig(out/'lambda_dynamics.png',dpi=160)
    plt.close(fig)


def make_report(out,config,selection,summary):
    lookup={(r['problem'],r['id']):r for r in summary}
    variants={v['id']:v for v in config['candidates']}
    periods=[];chosen_rows=[];ablations=[];diagnostics=[]
    for p in config['problems']:
        row=dict(problem=CN[p],baseline=value_cell(lookup[p,'sigma_k1']))
        for k in [1,5,10,20]: row[f'k{k}']=value_cell(lookup[p,f'square16_k{k}'])
        periods.append(row)
        chosen=selection['per_problem'][p]['lambda_winner']
        r=lookup[p,chosen]
        chosen_rows.append(dict(problem=CN[p],scheme=variants[chosen]['label'],lr=fmt(r['lr']),gap=value_cell(r),
                                versus_sigma=fmt(r['ratio_vs_sigma_k1']),
                                interval=f"[{fmt(r['ci_low_vs_sigma_k1'])}, {fmt(r['ci_high_vs_sigma_k1'])}]",
                                calls=fmt(r['median_evals_to_1e3'])))
        ablations.append(dict(problem=CN[p],original=value_cell(lookup[p,'square16_k1']),
                               lag=value_cell(lookup[p,'lag10_only']),hold=value_cell(lookup[p,'hold10_only']),
                               both=value_cell(lookup[p,'square16_k10'])))
        r1,r10=lookup[p,'square16_k1'],lookup[p,'square16_k10']
        diagnostics.append(dict(problem=CN[p],cos1=fmt(r1['median_cos_at_refresh']),cos10=fmt(r10['median_cos_at_refresh']),
                                lam1=fmt(r1['median_lambda_at_refresh']),lam10=fmt(r10['median_lambda_at_refresh']),
                                drift=fmt(r10['median_axis_current_abs_cos'])))
    global_table=[]
    for r in read_csv(out/'global_validation_ranking.csv')[:12]:
        global_table.append(dict(scheme=variants[r['id']]['label'],failure=r['failures']+'/48',
                                 score=fmt(r['final_score']),auc=fmt(r['auc_score'])))
    full=[]
    for r in summary:
        full.append(dict(problem=CN[r['problem']],scheme=variants[r['id']]['label'],lr=fmt(r['lr']),
                         gap=value_cell(r),iqr=f"[{fmt(r['q25'])}, {fmt(r['q75'])}]",
                         sigma=fmt(r['ratio_vs_sigma_k1']),original=fmt(r['ratio_vs_square16_k1'])))
    global_final=variants[selection['global_final']]['label']
    global_speed=variants[selection['global_speed']]['label']
    global_failures=sum(int(lookup[p,selection['global_final']]['failures']) for p in config['problems'])
    global_rosen=lookup['rosenbrock',selection['global_final']]
    positive_rosen=lookup['rosenbrock','square16_k10']
    global_reg=lookup['minibatch_regression',selection['global_final']]
    reference_reg=lookup['minibatch_regression','sigma_k1']
    reg_reduction=100*(1-float(global_reg['median_final_gap'])/float(reference_reg['median_final_gap']))
    description=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>ES 的 λ 方案与分布更新间隔实验</title><style>
body{{font:16px/1.8 system-ui,"Microsoft YaHei",sans-serif;background:#f8fafc;color:#172033;margin:0}}main{{max-width:1160px;margin:auto;padding:35px 28px 80px}}h1{{font-size:30px}}h2{{margin-top:36px;font-size:23px}}.box{{padding:16px 22px;background:white;border-left:4px solid #059669}}.scroll{{overflow-x:auto}}table{{width:100%;border-collapse:collapse;background:white;font-size:14px}}th,td{{padding:10px;border-bottom:1px solid #e2e8f0;text-align:left;white-space:nowrap}}th{{background:#e2e8f0}}img{{width:100%;height:auto}}figure{{margin:26px 0}}figcaption{{color:#64748b;font-size:14px}}pre{{background:#eaf0f7;padding:18px;white-space:pre-wrap;font-size:14px}}a{{color:#1d4ed8}}
</style><main><h1>Momentum ES：λ 方案与分布更新间隔</h1>
<p>2026-12-02。比较 29 个设置、6 个合成任务。先用 4 个种子选学习率，再用 8 个种子选方案，最后用 20 个新种子检验。全部图表已内嵌，报告可离线查看。</p>
<div class="box"><p><strong>验证集选出的跨任务最终误差方案：</strong>{global_final}。</p><p><strong>验证集选出的跨任务收敛速度方案：</strong>{global_speed}。</p><p>这里的“选出”只指预先定义的验证集准则，不表示在所有任务或所有随机种子上最好。下面同时展示按任务选择的方案在未参与选择的新种子上的表现。</p></div>
<p>在全新测试种子上，该跨任务候选共发生 {global_failures}/120 次发散。Rosenbrock 的最终误差中位数为 {fmt(global_rosen['median_final_gap'])}；正 cosine 平方的 k=10 方案更低，为 {fmt(positive_rosen['median_final_gap'])}，但发生 {positive_rosen['failures']}/20 次发散。回归任务中，跨任务候选的最终中位数相对 λ=1、自适应方差降低约 {reg_reduction:.0f}%。因此，本报告把稳定性与最低中位数分开呈现。</p>
<h2>更新规则</h2>
<p>每步仍然更新 x 和 momentum，并重新采样随机扰动。只在每 k 步的刷新时刻重新计算方向、λ 和 σ；其余步冻结扰动协方差。参数采样中心仍随当前 x 移动。令 h 为 cosine 的历史间隔，主要比较 h=k，消融则把 h 与 k 分开。</p>
<pre>刷新时：
u = m[t−1] / ||m[t−1]||
c = cos(m[t−1], m[t−1−h])
λ = 1 + (L−1) r(c)
C = d/(d−1+λ) · [I + (λ−1) uuᵀ]
σ² = 0.1² · clip(||m̂[t−1]|| / m_ref, 0.05², 1)

每步：εᵢ ~ N(0,C)，δᵢ = σεᵢ，使用 16 对正负扰动
g = mean([(f(x+δᵢ)−f(x−δᵢ))/(2σ)] εᵢ)
m = 0.9m + 0.1g；x ← x − η · bias_correct(m)</pre>
<p>λ 是方差比；tr(C)=d，所以改变形状不改变该时刻总扰动能量。前 10 步统一使用 λ=1、σ=0.1，以估计 m_ref。此后每 k 步刷新；历史不足或历史 momentum 为零时令 c=0，不读取未来信息。这里仍使用引导式估计，不乘 C⁻¹。</p>
<h2>实际探索的方案</h2>
<pre>λ=1：各向同性基线
固定 λ：4、16、64
正 cosine 线性：r(c)=max(c,0)
正 cosine 平方：r(c)=max(c,0)²（上一轮方案）
阈值平方：r(c)=clip((c−0.8)/0.2,0,1)²
EMA 自相关阈值：r(c)=clip((c−0.9ʰ)/(1−0.9ʰ),0,1)²
轴方向平方：r(c)=c²，反向但共线时也增大 λ

平方方案：L=4、16、64，k=1 或10；另测 L=16 时 k=5、20
其他映射：L=16，k=1 或10
两个消融：k=1,h=10；k=10,h=1
额外控制：λ=1、固定 σ；以及平方 λ、固定 σ（k=1/10）</pre>
<p>0.9ʰ 只是在独立、平稳输入噪声下 EMA 自相关的近似参照；它不是实际优化轨迹 cosine 的精确偏差。c² 方案利用了椭球轴不区分正负的性质，但也可能把来回振荡解释为可靠轴。</p>
<h2>每隔 k 步更新，效果如何？</h2>
<p>表格为新测试种子的最终 f−f* 中位数。所有列均自适应 σ，λ 上限16，使用正 cosine 平方映射。失败运行保留为 ∞，括号报告发散数。小于10⁻¹⁶ 的数不作精度优劣解读。</p>
{table(periods,[('problem','任务'),('baseline','λ=1，k=1'),('k1','k=1'),('k5','k=5'),('k10','k=10'),('k20','k=20')])}
{img(out/'periodic_comparison.png','新的20个测试种子；各设置独立校准学习率，k=1/10 的阴影表示四分位区间。')}
<h2>按任务选出的 λ 方案：新种子检验</h2>
<p>方案仅按验证集选择；此表没有根据测试集重新挑赢家。候选主集合均启用 momentum 模长控制的方差收缩，固定方差设置单列作控制。</p>
{table(chosen_rows,[('problem','任务'),('scheme','验证集选出的方案'),('lr','学习率'),('gap','新种子最终误差'),('versus_sigma','相对λ=1几何均值比'),('interval','95%配对区间'),('calls','到10⁻³的调用数')])}
{img(out/'selected_policies.png','验证集选择的方案与预先指定的基线对比；图中所有结果来自测试集。')}
<h2>29 个候选的完整筛选结果</h2>
<p>颜色和数字基于8个验证种子，以 λ=1、自适应 σ、每步更新为参照。负值更好、正值更差，−1表示相对误差约低一个数量级。精度下限为10⁻¹²，相同精度下主要比较收敛速度；!n 表示 n/8 次发散。</p>
{img(out/'validation_heatmap.png','这是选方案用的验证集，不是最终测试集。完整学习率扫描见 tuning.csv。')}
<p>跨任务排序先比较48次验证运行中的失败次数，再比较六个任务的最终相对误差 log10 均值；差距不超过0.05时优先选择平均收敛曲线更低者。下表为按失败次数和最终误差直接排序的前12个设置，最终选择还包含上述容差内的速度比较。</p>
{table(global_table,[('scheme','方案'),('failure','验证失败次数'),('score','平均最终log相对误差'),('auc','平均log误差曲线面积')])}
<h2>cosine 拉开间隔与冻结分布，各自起什么作用？</h2>
{table(ablations,[('problem','任务'),('original','k=1,h=1'),('lag','k=1,h=10'),('hold','k=10,h=1'),('both','k=10,h=10')])}
<p>k控制分布更新频率，h控制cosine取哪两个momentum。h变大减少相邻EMA的机械相关，k变大则会引入轴方向和尺度的滞后；两者不保证总是相互促进。</p>
{table(diagnostics,[('problem','任务'),('cos1','k=1的cos中位数'),('cos10','k=10的cos中位数'),('lam1','k=1的λ中位数'),('lam10','k=10的λ中位数'),('drift','k=10时轴与当前momentum的|cos|')])}
<p>cos和λ统计仅使用刷新时刻，排除相对误差低于10⁻¹⁰及发散后的阶段；轴方向对齐度则统计有效阶段的所有步骤。</p>
{img(out/'lambda_dynamics.png','正cosine方案在k=1与k=10时的λ轨迹，以及轴方向平方方案（如已进入测试）。增大间隔能避免部分饱和，但也可能使算法更多时间接近λ=1。')}
<h2>完整测试结果</h2>
{table(full,[('problem','任务'),('scheme','方案'),('lr','学习率'),('gap','最终中位数'),('iqr','四分位区间'),('sigma','相对λ=1几何比'),('original','相对原k=1几何比')])}
<h2>实验预算、可靠性与复现</h2>
<ul><li>每次运行1500步，每步16对扰动，共48,000次优化目标调用。回归任务的每次调用使用64个数据样本；同一步各扰动共享数据batch。所有候选使用相同种子流、初始点和函数预算。</li>
<li>学习率校准种子100–103：统一16个对数网格学习率，Rosenbrock使用相同的尺度换算；先最小化失败次数，再按最终误差和收敛速度选学习率。</li>
<li>方案验证种子500–507：选择各任务方案及跨任务方案。最终测试种子2000–2019：此前未用于任何选择。测试集只评估预先指定对照和验证集选出的方案。</li>
<li>固定方差控制不参与“自适应方差前提下最佳λ”的主排名，避免把σ的变化当成λ收益。selection.json也记录了包含控制组时的验证集选择。</li>
<li>95%区间使用按种子配对的10,000次bootstrap；遇到发散时不删除失败样本来计算有限的几何均值。比值统计的相对精度下限为10⁻¹⁶。</li>
<li>矩阵归一化、成对差分、回归oracle已检查。k=1精确复现上一轮六个任务的轨迹；通过记录momentum与轴向量验证了历史间隔、刷新时刻和块内协方差不变。</li>
<li>这是小规模合成任务筛选，有限候选和少量验证种子不能确定所有任务上的最优λ。特别是独立观测噪声下，单纯改变λ不能保证消除σ过度缩小造成的问题。</li></ul>
<pre>python -m pip install -r requirements.txt
python check_periodic_es.py
python lambda_search.py --out lambda_results
python plot_lambda_search.py --out lambda_results

单独运行每10步刷新、使用间隔10步cosine的方案：
python es_experiment.py --out results_k10 --update-interval 10 --cosine-lag 10</pre>
<p>config.json、selection.json记录完整配置和选择。validation_summary.csv、tuning.csv记录全部候选；test_summary.csv及test/*.npz记录新种子结果。运行计算耗时约{config.get('runtime_seconds',0):.1f}秒，不包含绘图。</p>
</main></html>'''
    (out/'report.html').write_text(description,encoding='utf-8')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',default='lambda_results')
    args=parser.parse_args()
    out=Path(args.out)
    config=json.loads((out/'config.json').read_text(encoding='utf-8'))
    selection=json.loads((out/'selection.json').read_text(encoding='utf-8'))
    summary=read_csv(out/'test_summary.csv')
    test={(r['problem'],r['id']):dict(np.load(out/'test'/f"{r['problem']}__{r['id']}.npz")) for r in summary}
    make_figures(out,config,selection,test,None)
    make_report(out,config,selection,summary)
    print('Saved',out/'report.html')


if __name__=='__main__':
    main()
