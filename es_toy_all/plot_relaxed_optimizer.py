"""Static scientific figures and self-contained latest experiment report."""
from pathlib import Path
import html,json
import numpy as np
from plot_lambda_search import plt,read_csv,img,table

root=Path('batch_ellipsoid_results/relaxed_optimizer')
c=json.loads((root/'config.json').read_text());f=json.loads((root/'frozen.json').read_text());audit=json.loads((root/'audit.json').read_text())
rows=read_csv(root/'test_summary.csv');matched=read_csv(root/'matched_summary.csv')
comps=read_csv(root/'comparisons.csv');details=read_csv(root/'case_comparisons.csv')
shapes=read_csv(root/'shape_comparisons.csv');shape_cases=read_csv(root/'shape_cases.csv');veto=read_csv(root/'veto_comparisons.csv')
null=read_csv(root/'null_summary.csv')
ranked=read_csv(root/'overall_ranking.csv')
names={'iso':'λ=1 基线','cos4':'原 cos','fresh4':'旧 fresh','validated4':'严格验证 κ=.5',
    'loose0':'仅降低门槛 κ=0','hold0':'低门槛＋缓慢回退','window8':'固定轴 8 步积累','guard4':'cos＋负证据否决','guard_no_veto':'同延迟 cos，无否决'}
eng={'iso':'Isotropic','cos4':'Original cosine','fresh4':'Previous fresh','validated4':'Strict validation',
    'loose0':'Zero margin','hold0':'Slow decay','window8':'8-step evidence','guard4':'Cosine + veto','guard_no_veto':'Delayed cosine, no veto'}
for m in ['cos4']+c['new']:names['iso_for_'+m]='λ=1，同'+names[m]+'参数';eng['iso_for_'+m]='Matched isotropic'
colors=dict(zip(c['primary'],['#34495e','#d35400','#268782','#3677ba','#7955a1','#1a99b2','#bd5659','#468336']))
regnames={'b64':'64 / step; 32,768 total','b256':'256 / step; 32,768 total','b256_long':'256 / step; 131,072 total'}
comp={(r['regime'],r['method'],r['reference'],r['group']):r for r in comps+shapes+veto}
lookup={(r['regime'],r['case'],r['method']):r for r in rows+matched}
def ci(r):return f"{float(r['ratio']):.3f} [{float(r['ci_low']):.3f}, {float(r['ci_high']):.3f}]"
def stat(rid,m,key):return float(np.mean([float(r['mean_'+key]) for r in rows if r['regime']==rid and r['method']==m]))
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','savefig.facecolor':'white'})

methods=c['primary'][1:]
points=[comp[r['id'],m,'iso','all'] for r in c['regimes'] for m in methods]
low=min(float(r['ci_low']) for r in points)*.9;high=max(float(r['ci_high']) for r in points)*1.1
fig,axs=plt.subplots(1,3,figsize=(14,6.5),sharey=True)
for ax,reg in zip(axs,c['regimes']):
    for j,m in enumerate(methods):
        r=comp[reg['id'],m,'iso','all'];p,lo,hi=[float(r[k]) for k in ['ratio','ci_low','ci_high']]
        ax.errorbar(p,j,xerr=[[p-lo],[hi-p]],fmt='o',color=colors[m],capsize=3)
        ax.annotate(f'{p:.3f}',(p,j),xytext=(0,8),textcoords='offset points',ha='center',fontsize=9)
    ax.axvline(1,ls='--',color='#64748b');ax.set(title=regnames[reg['id']],xlabel='Final regret / isotropic',xlim=(low,high),ylim=(-.6,len(methods)-.4));ax.grid(axis='x',alpha=.13)
axs[0].set_yticks(range(len(methods)),[eng[m] for m in methods]);axs[0].invert_yaxis()
fig.suptitle('Relaxed shape decisions: equal batch, rollout budget and calibration grid\n64 NEW test seeds; 8 fixed toys; paired bootstrap 95% intervals',fontsize=12)
fig.tight_layout(rect=(0,0,1,.90));fig.savefig(root/'comparison.png',dpi=160);plt.close(fig)

dl={(r['regime'],r['case'],r['method']):r for r in details}
cols=[(r['id'],m) for r in c['regimes'] for m in c['new']]
mat=np.array([[float(dl[rid,q['id'],m]['ratio']) for rid,m in cols] for q in c['cases']])
fig,ax=plt.subplots(figsize=(15.5,6.3));im=ax.imshow(np.log2(mat),cmap='RdBu_r',vmin=-1.5,vmax=1.5,aspect='auto')
for i,q in enumerate(c['cases']):
    for j,(rid,m) in enumerate(cols):
        r=dl[rid,q['id'],m];mark='*' if float(r['ci_high'])<1 or float(r['ci_low'])>1 else ''
        ax.text(j,i,f'{mat[i,j]:.2f}{mark}',ha='center',va='center',fontsize=9,color='white' if abs(np.log2(mat[i,j]))>.9 else '#172033')
ax.set_yticks(range(8),[q['id'].replace('_',' ') for q in c['cases']]);ax.set_xticks(range(12),[rid+'\n'+m for rid,m in cols]);ax.tick_params(length=0)
for x in [3.5,7.5]:ax.axvline(x,color='white',lw=4)
ax.set_title('All relaxed candidates and tasks retained: final regret / isotropic\n* nominal interval excludes 1; multiple comparisons are unadjusted',pad=14)
fig.colorbar(im,ax=ax,label='log2 regret ratio',shrink=.7);fig.tight_layout();fig.savefig(root/'tasks.png',dpi=160);plt.close(fig)

nom=f['nominee'];display=list(dict.fromkeys(['iso','cos4','validated4',nom]))
fig,axs=plt.subplots(2,3,figsize=(14,8))
for i,rid in enumerate(['b64','b256_long']):
    reg=next(r for r in c['regimes'] if r['id']==rid)
    for j,case in enumerate(['sampled_quad','sampled_ellipse','greedy_valley']):
        ax=axs[i,j]
        for m in display:
            with np.load(root/'test'/f'{rid}__{case}__{m}.npz') as z:loss=z['losses'][:,0]
            x=np.arange(len(loss))*2*reg['pairs']*reg['prompts'];ax.plot(x,np.median(loss,axis=1),label=eng[m],color=colors[m],lw=1.6)
            if m in ['iso',nom]:ax.fill_between(x,*np.quantile(loss,[.25,.75],axis=1),color=colors[m],alpha=.09)
        ax.set(yscale='log',title=case.replace('_',' ')+' | '+rid,xlabel='Rollouts',ylabel='Median regret');ax.grid(alpha=.13)
handles,labels=axs[0,0].get_legend_handles_labels();fig.legend(handles,labels,ncol=len(display),loc='upper center',frameon=False)
fig.tight_layout(rect=(0,0,1,.94));fig.savefig(root/'curves.png',dpi=160);plt.close(fig)

fig,axs=plt.subplots(1,3,figsize=(14,4.8))
for ax,reg in zip(axs,c['regimes']):
    for m in ['cos4','validated4']+c['new']:
        tr=[]
        for q in c['cases']:
            with np.load(root/'test'/f'{reg["id"]}__{q["id"]}__{m}.npz') as z:tr.append(z['trace_lambda'][:,0].mean(axis=1));x=z['trace_rollouts'][:,0,0]
        ax.plot(x,np.mean(tr,axis=0),color=colors[m],label=eng[m],lw=1.4)
    ax.set(title=regnames[reg['id']],xlabel='Rollouts',ylabel='Mean lambda',ylim=(.95,4.05));ax.grid(alpha=.13)
handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,ncol=3,loc='upper center',frameon=False)
fig.tight_layout(rect=(0,0,1,.84));fig.savefig(root/'lambda.png',dpi=160);plt.close(fig)

sm=['cos4']+c['new'];fig,axs=plt.subplots(1,3,figsize=(14,5.7),sharey=True)
sr=[r for r in shapes if r['group']=='all'];lo=min(float(r['ci_low']) for r in sr)*.9;hi=max(float(r['ci_high']) for r in sr)*1.1
for ax,reg in zip(axs,c['regimes']):
    for i,m in enumerate(sm):
        r=comp[reg['id'],m,'iso_for_'+m,'all'];p,l,h=[float(r[k]) for k in ['ratio','ci_low','ci_high']]
        ax.errorbar(p,i,xerr=[[p-l],[h-p]],fmt='o',color=colors[m],capsize=3)
    ax.axvline(1,ls='--',color='#64748b');ax.set(title=regnames[reg['id']],xlabel='Final regret / matched isotropic',xlim=(lo,hi));ax.grid(axis='x',alpha=.13)
axs[0].set_yticks(range(len(sm)),[eng[m] for m in sm]);axs[0].invert_yaxis()
fig.suptitle('Only change shape: same beta, learning rate, sigma and random seeds\nIsotropic matches each parent method\'s selected hyperparameters',fontsize=12)
fig.tight_layout(rect=(0,0,1,.88));fig.savefig(root/'shape_only.png',dpi=160);plt.close(fig)

fig,axs=plt.subplots(1,2,figsize=(13.5,5.8));methods=c['primary']
for ax,key,title in [(axs[0],'mean_lambda','Mean lambda under constant expected reward'),(axs[1],'active_fraction','Updates with lambda > 1.1 under constant reward')]:
    vals=[np.mean([float(r[key]) for r in null if r['method']==m]) for m in methods]
    bars=ax.barh(range(len(methods)),vals,color=[colors[m] for m in methods])
    ax.set_yticks(range(len(methods)),[eng[m] for m in methods]);ax.invert_yaxis();ax.set_title(title,fontsize=10)
    ax.set_xlim(0,max(vals)*1.18 if max(vals)>0 else 1)
    for b,v in zip(bars,vals):ax.text(v+max(vals)*.015,b.get_y()+b.get_height()/2,f'{v:.3f}',va='center',fontsize=9)
fig.suptitle('Null diagnostic: independent Bernoulli(0.5), not an optimization task\nEqual weighting of d=12/80, directions=8/32, beta=.9/.98; 64 replicates per cell',fontsize=11)
fig.tight_layout(rect=(0,0,1,.88));fig.savefig(root/'null.png',dpi=160);plt.close(fig)

summary=[];sampled=[];shape_table=[];behavior=[]
for m in c['primary']:
    summary.append(dict(method=names[m],**{r['id']:ci(comp[r['id'],m,'iso','all']) for r in c['regimes']}))
    sampled.append(dict(method=names[m],**{r['id']:ci(comp[r['id'],m,'iso','sampled']) for r in c['regimes']}))
for m in sm:shape_table.append(dict(method=names[m],**{r['id']:ci(comp[r['id'],m,'iso_for_'+m,'all']) for r in c['regimes']}))
for reg in c['regimes']:
    for m in ['validated4']+c['new']:behavior.append(dict(regime=reg['id'],method=names[m],lambda_=f"{stat(reg['id'],m,'lambda'):.3f}",
        isotropic=f"{100*stat(reg['id'],m,'isotropic'):.1f}%",active=f"{100*stat(reg['id'],m,'active'):.1f}%",veto=f"{100*stat(reg['id'],m,'veto'):.2f}%"))
cols=[('method','方法'),('b64','64/步，32,768总量'),('b256','256/步，32,768总量'),('b256_long','256/步，131,072总量')]
ranking_table=[dict(rank=r['rank'],method=names[r['method']],score=ci(r)) for r in ranked]
verdict=(root/'interpretation.txt').read_text(encoding='utf-8') if (root/'interpretation.txt').exists() else '完整结果见下表。'
interpretation=''.join('<p>'+html.escape(p)+'</p>' for p in verdict.strip().split('\n\n'))
payload=[]
for r in details:payload.append(dict(r,phase='primary'))
sc={(r['regime'],r['case'],r['reference']):r for r in shape_cases}
for r in matched:
    parent=sc[r['regime'],r['case'],r['method']]
    payload.append(dict(r,phase='matched',reference=r['parent'],ratio=1/float(parent['ratio']),
        ci_low=1/float(parent['ci_high']),ci_high=1/float(parent['ci_low'])))
data=json.dumps(dict(rows=payload,names=names),ensure_ascii=False)
page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>放宽λ判断：最新优化实验</title><style>
body{margin:0;background:#f4f7fb;color:#182536;font:17px/1.85 system-ui,"Microsoft YaHei",sans-serif}main{max-width:1180px;margin:28px auto;background:white;padding:35px 44px;border-radius:14px}h1{font-size:32px;line-height:1.4}h2{font-size:24px;margin-top:36px}a{color:#1765a6}pre{background:#edf3f9;padding:18px;white-space:pre-wrap;overflow-wrap:anywhere;font-size:14px}img{width:100%;height:auto}figure{margin:25px 0}figcaption{font-size:14px;color:#526477}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:9px 11px;border-bottom:1px solid #dce4ed;text-align:left;white-space:nowrap}th{background:#edf3f9}.lead{background:#e9f3ff;padding:20px;border-left:5px solid #2868a9}.note{padding:18px;background:#fff4e3;border-left:4px solid #bd7b27}select,input{font:inherit;padding:7px;margin:6px}li{margin:8px 0}@media(max-width:700px){main{padding:20px;margin:0}h1{font-size:25px}}</style><main>
<h1>放宽 λ 判断：最新实际优化实验</h1>
<p>8类toy · 64个全新测试种子 · 每组所有方法batch和总rollout一致 · <a href="../../README.txt">复现说明</a> · <a href="../../relaxed_alignment_es.py">算法代码</a></p>
<div class="lead">'''+interpretation+'''</div>
<h2>当前综合排序</h2>
<p>三个预算组各占1/3、8个任务等权，先除以各自预算下的球形基线，再对最终regret比值取几何平均。小于1更好。这是跨预算的描述性汇总，不是把不同预算当成同一实验；表中名次按点估计排列，不表示每个相邻名次都有显著差异。区间同时保留三个预算间的种子相关性。</p>
'''+table(ranking_table,[('rank','名次'),('method','方法'),('score','综合regret比值 [95%区间]')])+'''
<p>分预算看，64与256短组由cos＋否决版居首；256长组由原cos居首。<a href="overall_ranking.csv">综合排序CSV</a></p>
<h2>1. 实际效果：全部候选均保留</h2>
<p>比值为最终regret／独立调参λ=1，小于1更好。对8个固定任务和64个种子取配对几何均值；括号为按种子成簇的20,000次配对bootstrap 95%区间，任务未重采样。区间条件于选定参数，不包含4个校准种子的选择不确定性；多项区间未作多重比较校正。</p>
<div class="scroll">'''+table(summary,cols)+'''</div>
'''+img(root/'comparison.png','每个面板内部预算相同。64与256短组总量均为32,768，更新步数分别512与128；256长组为512步、总量131,072。')+'''
<p>所有主方法分别获得同样的3个β（0/.9/.98）×14个学习率×5个σ，共210个候选，每个候选4个校准种子。未改动的四个对照复用逐字节相同的校准原始数据；只节省重复计算，没有使用旧测试成绩选参数。新测试种子为117000–117063，之前从未用于本轮选择。β=0允许球形基线退回无momentum。</p>
<p>测试前仅根据24个“任务×预算”单元的校准成绩预先提名的方案是：<b>'''+names[nom]+'''</b>。所有其他候选也完整测试并列出；不能从测试表中再挑最好者，冒充预先选定方案。源码、提名与全部所选参数均保存哈希。每个固定算法获得210个超参数候选；横向比较四个新算法还包含额外的算法筛选，不把整个新家族的总搜索费用说成与单个基线相同。</p>
<h2>2. 到底放宽了哪里</h2>
<p>所有方法均使用 C=d/(d−1+λ)·[I+(λ−1)uuᵀ]，trace(C)=d。改变λ不会额外增加平均扰动平方长度dσ²。hᵢ=δᵢC⁻¹εᵢ用于方向诊断；实际参数更新继续使用原raw ES＋momentum，与基线一致。平方对齐不区分轴的正负；本轮不重置momentum。</p>
<pre>S = [||Σhᵢ||² − Σ||hᵢ||²] / [B(B−1)]
P = [(Σuᵀhᵢ)² − Σ(uᵀhᵢ)²] / [B(B−1)]
A = P − S/d
sS、sP、sA：删去一个独立方向的jackknife误差量。</pre>
<ul><li><b>仅降低门槛：</b>严格版的κ=.5改为0，其他时序不变；用来检验仅放宽置信余量是否足够。</li>
<li><b>低门槛＋缓慢回退：</b>κ=0，每4步才改形状；其他步保持λ。log λ上升权重.5、下降权重.2。换轴时先将旧的λ−1乘以新旧轴夹角余弦的平方，避免把旧轴的集中度完整转给不相关的新轴。</li>
<li><b>固定轴8步积累：</b>窗口开始前固定候选轴，累计每一步内部的S、P和误差平方，绝不计算跨时刻hᵢᵀhⱼ。采用q=P₊/(S₊+.25sS)，优势可靠度A₊/(A₊+.25sA)，并用momentum转向与参数位移折扣。λ_target=1+3√quality，再平滑更新。它估计沿轨迹的平均能量，不是当前梯度对齐度的无偏估计，误差合并与漂移折扣均为工程规则。</li>
<li><b>cos＋负证据否决：</b>先用lag=10的momentum余弦提出λ，只有S&gt;0且A+sA&lt;0时才否决，退回λ_target=1。其余情况，包括信息不足，保留cos提出的探索。每4步对候选轴作判断，并在下一步使用验证过的同一条轴。</li></ul>
<pre>λ_cos = 1 + 3 max(cos(m_t,m_{t−10}),0)²
明确负证据：S &gt; 0 且 A+sA &lt; 0
λ_target = 1（有负证据）；否则 λ_cos
下一步增大：sqrt(λ_current · λ_target)；降低：λ_target。</pre>
<p>κ=0不是“无噪声”；sA也不是严格置信界。放宽判断是允许更多探索，不能解释为更准确地知道了真实梯度。所有轴都在新奖励进入前选定；λ用于被验证的同一条轴。</p>
<h2>3. 逐任务结果与随机回答噪声</h2>
<p>toy正确率为p_j(x)=exp[−E_j(x)]，有8类题；E_j采用二次、病态二次或弯曲谷。regret=1−mean_j p_j(x)，由解析期望计算，仅用于评估。greedy对正负扰动共享题目阈值；sampled共享题型但独立抽回答。方向之间独立抽题。二元奖励和greedy设置参考<a href="https://arxiv.org/html/2509.24372">ES at Scale</a>，阈值模型及独立回答是toy建模选择，不是LLM实验，也不是对论文噪声分布的复现。</p>
<div class="scroll">'''+table(sampled,cols)+'''</div>
<p>上表只含3个sampled条件。中心正确率接近1时中心奖励噪声会降低，但扰动点正确率未必接近1，因此不能仅凭momentum小就认定有限差分噪声小。</p>
'''+img(root/'tasks.png','所有任务与四个放宽版本均保留；色阶饱和时以格内数值为准。其余主方法的逐任务结果可在下方筛选。')+img(root/'curves.png','曲线为种子中位数；阴影为四分位范围，不是均值的置信区间。显示预先提名的候选，包含弯曲谷反例。')+'''
<h2>4. λ是否真正启用，以及形状本身的作用</h2>
'''+img(root/'lambda.png','对任务与种子等权平均的实际采样λ。统计使用的λ与当步真正采样分布一致。')+'''
<p>下表去掉前8步warmup，对时间、种子和固定任务等权平均；“每步否决率”按所有更新步计算，而非仅按每4步的检查时点计算。</p>
<div class="scroll">'''+table(behavior,[('regime','分组'),('method','方法'),('lambda_','平均λ'),('isotropic','λ≤1.01'),('active','λ>1.1'),('veto','每步否决率')])+'''</div>
<p>下面把每个方法的β、学习率、σ原样交给λ=1，再用相同随机种子运行。比值方向仍为“椭球方法／同参数λ=1”。这隔离了形状规则，但同参数λ=1没有额外重新调参，不应替代主表的独立调参基线。</p>
<div class="scroll">'''+table(shape_table,cols)+'''</div>
'''+img(root/'shape_only.png','用相同参数关闭椭球，观察收益能否归因于形状，而不是β、学习率或σ的选择。')+'''
<p>另设guard_no_veto消融：保持guard版同样的一步延迟、候选轴时序和β/学习率/σ，仅关闭否决。guard／无否决的全任务比值分别为：'''+ '；'.join(r['id']+' '+ci(comp[r['id'],'guard4','guard_no_veto','all']) for r in c['regimes'])+'''。这能区分负证据否决的效果与cos规则本身的效果。</p>
<h2>5. 放宽判断的代价：零信号诊断</h2>
<p>固定期望奖励0.5，所有点正负两侧独立产生Bernoulli奖励；d=12/80、方向数8/32、β=.9/.98，每格64条128步轨迹。所有方法使用同样奖励和Gaussian方向。下图仅统计无信号时的集中度，不能等同于严格误报率，也不表示在真实目标上的后悔值。</p>
'''+img(root/'null.png','放宽规则是否增加纯噪声下的集中，需要与实际优化收益一起判断。')+'''
<h2>6. 可检索的全部运行摘要</h2>
<p>主比较参考独立调参λ=1；同参数消融的参考是其父方法，表内列明。逐种子原始轨迹与所有失败均保留。</p>
<div><label>分组<select id="regime"><option>b64</option><option>b256</option><option>b256_long</option></select></label><label>类型<select id="phase"><option value="primary">主比较</option><option value="matched">同参数消融</option></select></label><label>任务<select id="case">'''+''.join('<option>'+q['id']+'</option>' for q in c['cases'])+'''</select></label><input id="search" placeholder="筛选方法"><span id="count"></span></div>
<div class="scroll"><table><thead><tr><th>方法</th><th>参考</th><th>β</th><th>学习率</th><th>σ</th><th>中位regret</th><th>最终比值</th><th>95%区间</th><th>平均λ</th><th>λ≤1.01</th><th>失败数</th></tr></thead><tbody id="results"></tbody></table></div>
<h2>7. 审计与复现</h2>
<p>本轮'''+str(audit['primary_runs'])+'''次主测试、'''+str(audit['matched_runs'])+'''次同参数消融；数值失败分别为'''+str(audit['primary_failures'])+'''、'''+str(audit['matched_failures'])+'''。已从原始NPZ重算全部校准/测试摘要，核对相同batch、预算、独立种子和冻结源码。短256组仅用长校准前128步；测试按其单独选择的参数运行。</p>
<p>在线自适应λ；σ、β、学习率校准后固定。解析梯度只用于离线日志；该日志对应未平滑目标，与控制器针对的Gaussian平滑目标有区别，不能作为无偏对齐检验。8个固定toy、4个校准种子和有限网格不构成新任务或LLM上的稳健保证。</p>
<p><a href="../../README.txt">完整复现命令</a> · <a href="../../study_relaxed_optimizer.py">实验运行器</a> · <a href="../../relaxed_alignment_es.py">算法与奖励API</a> · <a href="comparisons.csv">主比较CSV</a> · <a href="shape_comparisons.csv">同参数CSV</a> · <a href="null_summary.csv">零信号CSV</a> · <a href="audit.json">审计</a> · <a href="../../es_toy_all.zip">最新全部文件ZIP</a></p>
</main><script>
const DATA='''+data+''';function build(){const rg=document.getElementById('regime').value,ph=document.getElementById('phase').value,cs=document.getElementById('case').value,q=document.getElementById('search').value.toLowerCase();const rs=DATA.rows.filter(r=>r.regime===rg&&r.phase===ph&&r.case===cs&&(!q||(r.method+' '+DATA.names[r.method]).toLowerCase().includes(q)));const body=document.getElementById('results');body.replaceChildren();for(const r of rs){const tr=document.createElement('tr');const cells=[DATA.names[r.method],DATA.names[r.reference],r.beta,r.lr,r.sigma,Number(r.median_final).toPrecision(4),Number(r.ratio).toFixed(4),'['+Number(r.ci_low).toFixed(4)+', '+Number(r.ci_high).toFixed(4)+']',Number(r.mean_lambda).toFixed(3),(100*Number(r.mean_isotropic)).toFixed(1)+'%',r.failures];for(const value of cells){const td=document.createElement('td');td.textContent=value;tr.appendChild(td)}body.appendChild(tr)}document.getElementById('count').textContent=rs.length+' 个方法'}for(const id of ['regime','phase','case','search'])document.getElementById(id).addEventListener('input',build);build();
</script></html>'''
(root/'report.html').write_text(page,encoding='utf-8');print('Saved',root/'report.html')
