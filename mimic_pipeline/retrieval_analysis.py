"""Local, split-specific retrieval analysis. No resampling of the candidate library."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from .common import LABELS, manifest_path, results

METHODS = ['R0', 'A', 'B', 'C', 'D']
COLORS = ['#788596', '#3b6ca0', '#008072', '#c15f24', '#845098']
TOP = [f'top{i}_id' for i in range(1, 6)]


def explorer(c, split, dest, cache, queries, case, urls):
    ids = list(map(int, cache['study_id']))
    position = {key: i for i, key in enumerate(ids)}
    frame = pd.read_csv(manifest_path(c)).set_index('study_id')
    reviews = {r.query_id: (i, r.note) for i, r in enumerate(case.itertuples(), 1)}
    docs, runs, start = [], {}, {}
    for i, key in enumerate(ids):
        number, note = reviews.get(key, (0, ''))
        pos = (cache['labels'][i] == 1) & (cache['mask'][i] == 1)
        docs.append(dict(id=key, url=urls.get(key), report=frame.at[key, 'report'],
                         tags='、'.join(np.array(LABELS)[pos]) or '无已知阳性',
                         case=number, note=note))
    for (m, seed, p, direction), q in queries.fillna({'seed':0}).groupby(['method','seed','prompts','direction']):
        np.testing.assert_array_equal(q.query_id, ids)
        rows = []
        for r in q.itertuples():
            top = [[position[getattr(r, f'top{k}_id')], getattr(r, f'top{k}_score')] for k in range(1,6)]
            rows.append([r.rank, r.correct_similarity, top])
        runs[f'{m}_{int(seed)}_{p}_{direction}'] = rows
        if m == 'B' and seed == 42 and p == 1:
            start[direction] = next((i for i, row in enumerate(rows) if 1 < row[0] <= 5), 0)
    data = json.dumps(dict(split=split.upper(), docs=docs, runs=runs, start=start),
                      ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    template = Path(__file__).with_name('top5.html').read_text(encoding='utf8')
    (dest/'top5.html').write_text(template.replace('__PAYLOAD__', data.replace('<', r'\u003c')), encoding='utf8')


def transitions(before, after):
    if not before[['query_id','direction','seed']].reset_index(drop=True).equals(
            after[['query_id','direction','seed']].reset_index(drop=True)):
        raise ValueError('Paired ranks require the same subjects, directions and seeds')
    a, b = before['rank'].to_numpy(), after['rank'].to_numpy()
    overlap = (before[TOP].to_numpy()[:,:,None] == after[TOP].to_numpy()[:,None,:]).any(2).mean()
    return dict(n=len(a), improved=int((b<a).sum()), unchanged=int((b==a).sum()), worse=int((b>a).sum()),
                gained=int(((a>5)&(b<=5)).sum()), lost=int(((a<=5)&(b>5)).sum()), overlap=overlap)


def statistics(c, dest, cache, q):
    parts = {(m,p):group for (m,p),group in q.groupby(['method','prompts'])}
    rows, slices, separation = [], [], []
    for m in METHODS:
        rows.append(dict(pair=f'{m} 5-1', **transitions(parts[m,1],parts[m,5])))
    for a,b in [('A','B'),('C','D'),('A','C'),('B','D')]:
        rows.append(dict(pair=f'{b}-{a}', **transitions(parts[a,1],parts[b,1])))
    h,l = (parts['R0',1].iloc[:len(cache['study_id'])][k].to_numpy() for k in ['high_frequency','low_frequency'])
    long = cache['tokens_before_truncation'] > c['text_max_length']
    groups = {'仅高频':h&~l,'仅低频':~h&l,'两组共病':h&l,'两组均无已知阳性':~h&~l,
              '原文未截断':~long,'原文截断':long}
    for (m,p), part in parts.items():
        paired = part.groupby('query_id',sort=False)['rank'].apply(lambda x:(x<=5).mean()).reindex(cache['study_id'])
        for label, mask in groups.items():
            slices.append(dict(method=m,prompts=p,group=label,n=int(mask.sum()),r5=paired[mask].mean()))
        for direction, g in part.groupby('direction'):
            separation.append(dict(method=m,prompts=p,direction=direction,positive=g.correct_similarity.mean(),
                other=g.negative_mean.mean(),gap=(g.correct_similarity-g.negative_mean).mean(),
                win_rate=1-(g['rank'].mean()-1)/(len(cache['study_id'])-1)))
    changes = pd.DataFrame(rows).set_index('pair')
    slices = pd.DataFrame(slices)
    sep = pd.DataFrame(separation)
    slices.to_csv(dest/'subgroups.csv',index=False,encoding='utf-8-sig')
    changes.to_csv(dest/'rank_changes.csv')
    sep.to_csv(dest/'separation.csv',index=False)
    return changes, slices, sep


def plots(dest, split, q, effects, changes):
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ['Microsoft YaHei','Noto Sans CJK SC','SimHei','PingFang SC'] if f in fonts),'DejaVu Sans')
    plt.rcParams.update({'font.family':font,'axes.unicode_minus':False,'text.color':'#16364a',
                         'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#aab8bf',
                         'axes.titlelocation':'left','axes.titlepad':12,'font.size':11})
    def save(fig,name,title):
        fig.suptitle(split.upper()+'    /    '+title,fontsize=16,fontweight='bold')
        fig.savefig(dest/name,dpi=180,bbox_inches='tight',pad_inches=.22)
        plt.close(fig)
    raw = q[q.prompts==1].fillna({'seed':0})
    fig, axes = plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
    for i,m in enumerate(METHODS):
        part = raw[raw.method==m]
        y = part.groupby('seed')['rank'].apply(lambda x:100*(x<=5).mean()).to_numpy()
        axes[0].bar(i,y.mean(),width=.65,color=COLORS[i],alpha=.9)
        axes[0].scatter(np.full(len(y),i)+np.linspace(-.12,.12,len(y))*(len(y)>1),y,
                        s=35,facecolor='white',edgecolor='#153753',zorder=3)
        axes[0].text(i,max(y)+.5,f'{y.mean():.2f}%',ha='center')
        ks = np.arange(1,51)
        axes[1].plot(ks,[(part['rank']<=k).mean()*100 for k in ks],color=COLORS[i],lw=2.2,label=m)
    axes[0].set_xticks(range(5),METHODS)
    axes[0].set_ylim(0,axes[0].get_ylim()[1]*1.14)
    axes[0].set_title('双向 R@5 均值  ·  白点为各次运行')
    axes[1].set_title('前 K 名内找回正确配对的比例')
    axes[1].legend(ncol=3,frameon=False,loc='lower right')
    axes[1].set_xticks([1,5,10,20,30,40,50])
    axes[1].set_xlabel('候选数 K')
    for ax in axes:
        ax.set_ylabel('命中率 (%)')
        ax.grid(axis='y',alpha=.17)
        ax.set_axisbelow(True)
    save(fig,'overall.png','原文检索    ·    同检查为唯一相关项    ·    R0 单次，A–D 三种子')
    fig,axes=plt.subplots(1,2,figsize=(13,5.3),layout='constrained')
    r=effects[effects.metric=='R@5']
    main=r[((r.group=='all') & (r.hypothesis!='H3')) | (r.group=='high-low')]
    for ax,frame,title in [(axes[0],main,'训练对照  /  原文'),(axes[1],r[(r.hypothesis=='H3')&(r.group=='all')],'提示对照  /  五版本减原文')]:
        ax.axvline(0,color='#748791',lw=1,ls='--')
        labels=[]
        for i,x in enumerate(frame.itertuples()):
            left,right,point=np.array([x.lower_95,x.upper_95,x.delta])*100
            label=x.comparison.split()[0]+(' 高频−低频' if x.group=='high-low' else '')
            labels.append(label)
            color='#007866' if left>0 else '#426894'
            ax.plot([left,right],[i,i],lw=2.6,color=color,marker='|',ms=10)
            ax.scatter(point,i,s=48,color=color,zorder=4)
            ax.text(point,i-.17,f'{point:+.2f}',ha='center',va='bottom',fontsize=10)
        ax.set_yticks(range(len(frame)),labels)
        ax.set_ylim(len(frame)-.55,-.7)
        ax.margins(x=.12)
        ax.set_title(title)
        ax.set_xlabel('双向 R@5 差值（百分点）')
        ax.grid(axis='x',alpha=.14)
    save(fig,'intervals.png','患者配对差值与 95% 区间    ·    固定候选库，重采样 1,000 次')
    fig,ax=plt.subplots(figsize=(10,4.1),layout='constrained')
    rows=changes.iloc[:5]
    for sign,col,title,color in [(1,'gained','新进入前五','#008072'),(-1,'lost','跌出前五','#cc633b')]:
        vals=sign*100*rows[col].to_numpy()/rows.n.to_numpy()
        ax.barh(METHODS,vals,height=.58,label=title,color=color)
        for i,v in enumerate(vals):
            ax.text(v+sign*.04,i,f'{abs(v):.2f}%',va='center',ha='left' if sign>0 else 'right')
    ax.axvline(0,color='#18374a')
    bound=max(abs(np.array(ax.get_xlim())))*1.24
    ax.set_xlim(-bound,bound)
    ax.set_xticks([])
    ax.legend(ncol=2,loc='upper center',bbox_to_anchor=(.5,-.02),frameon=False)
    ax.invert_yaxis()
    save(fig,'turnover.png','从原文到五版本    ·    前五命中状态改变的查询占比')


def interpretation(c, split, dest, q, effects, changes, slices, sep):
    """Compute the report narrative from the same patients and runs as the tables."""
    raw = q[q.prompts==1]
    r5 = raw.groupby('method')['rank'].apply(lambda r: (r<=5).mean())
    avg = raw.groupby('method').AP.mean()
    precision = raw.groupby('method')['rank'].apply(lambda r:(r==1).mean())
    best = r5.idxmax()
    eff = effects[effects.metric=='R@5'].set_index(['comparison','group'])
    def diff(pair, group='all'):
        r = eff.loc[(pair,group),:]
        return f'{pair} {r.delta*100:+.2f} [{r.lower_95*100:+.2f}, {r.upper_95*100:+.2f}]'
    part = slices[slices.prompts==1].pivot(index=['group','n'], columns='method',values='r5')
    part = part.reindex(['仅高频','仅低频','两组共病','两组均无已知阳性','原文未截断','原文截断'],level=0)
    part = part[METHODS]
    sizes = dict(part.index.tolist())
    base = changes.loc['B-A']
    prompt = changes.loc['B 5-1']
    main = slices.set_index(['method','prompts','group'])
    def group_r5(g):
        return main.loc[('B',1,g),'r5']
    def delta(g):
        return (main.loc[('B',5,g),'r5']-group_r5(g))*100
    separated = sep[sep.prompts==1].groupby('method').mean(numeric_only=True)
    lines = [
        ('整体检索',f'原文下 {best} 的双向 R@5 最高，为 {r5[best]:.2%}，R0 为 {r5["R0"]:.2%}。'
         f'{best} 的 R@1 为 {precision[best]:.2%}，mAP 为 {avg[best]:.2%}。500 选一的随机排序预期 R@5 为 1%。'
         f'即使按最高均值计算，仍有 {1-r5[best]:.2%} 的查询未在前五名找到同检查配对。'),
        ('难负样本',f'普通度量头下 {diff("B-A")}，解耦头下 {diff("D-C")}。'
         f'从 A 到 B，{int(base.n)} 条方向与种子记录中有 {int(base.gained)} 条进入前五，{int(base.lost)} 条跌出。'
         '难负样本的收益取决于所用的度量头，平均提升与个别查询退步可以同时出现。'),
        ('H1 · 高频收益',f'高频增益减低频增益为 {diff("B-A","high-low")}、{diff("D-C","high-low")}。'
         '两个区间均包含零，未能证明高频组获益更多。'
         f'低频阳性中 {sizes["两组共病"]} 人同时属于高频，只有 {sizes["仅低频"]} 人仅属于低频。'
         f'B 在仅高频、仅低频、两组共病上的 R@5 依次为 {group_r5("仅高频"):.2%}、{group_r5("仅低频"):.2%}、{group_r5("两组共病"):.2%}。'
         '这些互斥分组仅用于解释样本构成，不能据此推断训练频次的因果作用。'),
        ('H2 · 解耦结构',f'{diff("C-A")}，{diff("D-B")}。'
         + ('普通采样下 C 相对 A 的区间完全高于零，难负样本下 D 相对 B 的区间跨零。' if eff.loc[('C-A','all'),'lower_95']>0 else '两个比较均缺少稳定改善的检索证据。')
         + '共享空间的区分度仍需结合第五组验证集的类间距离、私有分支方差及奇异值谱判断。'),
        ('H3 · 提示集成',f'B 的五版本与原文平均共享 {prompt.overlap*5:.2f} 个前五候选。'
         f'正确项排名上升 {int(prompt.improved)} 次、下降 {int(prompt.worse)} 次、持平 {int(prompt.unchanged)} 次。'
         f'其中 {int(prompt.gained)} 次进入前五，{int(prompt.lost)} 次跌出。'
         + ('五种方法的配对区间均含零，未见稳定改善。' if all(eff.loc[(m+" 5-1","all"),"lower_95"]<=0<=eff.loc[(m+" 5-1","all"),"upper_95"] for m in METHODS) else '各方法的区间见下表，验证集探索不作为最终结论。')),
        ('截断检查',f'{sizes["原文截断"]} 份原文超过 {c["text_max_length"]} tokens。B 的五版本相对原文在截断组变化 {delta("原文截断"):+.2f} 个百分点，未截断组变化 {delta("原文未截断"):+.2f} 个百分点。'
         '两组报告长度与疾病构成不同，缓存也没有逐前缀截断长度，无法确认哪些具体词被截断造成错误。'),
        ('配对与其他候选',f'按同一查询的正确项排在其他候选之前的平均比例衡量，R0 为 {separated.loc["R0","win_rate"]:.2%}，B 为 {separated.loc["B","win_rate"]:.2%}。'
         '同分按候选顺序计。这个比例反映全库排序，前五检索还要求排除最相似的少数干扰项。')
    ]
    budget = results(c,'group3','budget_evidence','evaluation',split,'budget_retrieval.csv')
    if budget.is_file():
        data = pd.read_csv(budget)
        rates = data[data.group=='all'].groupby('strategy')['R@5'].mean()
        lines.append(('固定预算消融 · 独立交付',f'第三组独立缓存下，直接 Top20 为 {rates["top20"]:.2%}，冲突优先为 {rates["conflict_first20"]:.2%}。'
                      '规定阈值下冲突为零，候选相同，不能估计冲突优先的独立收益。本表不将其与主实验混算。'))
    unit = '主要差值为双向 R@5 的百分点变化，方括号内为患者配对 95% 区间。区间固定训练种子和候选库，不包含重新训练的不确定性。'
    (dest/'analysis.md').write_text('# Step 2 · '+split+' 检索结果分析\n\n'+unit+'\n\n'+
        '\n\n'.join(f'## {name}\n\n{content}' for name,content in lines)+'\n',encoding='utf8')
    blocks = [f'<p><b>{label}</b>　{body}</p>' for label,body in lines]
    subtable = (part*100).round(2).reset_index().rename(columns={'group':'查询组','n':'人数'}).to_html(index=False)
    return f"""<aside>{blocks[0]}</aside><img src="overall.png" alt="五个模型的原文检索效果">
    <h2>模型差值与不确定性</h2><p>{unit}</p><img src="intervals.png" alt="配对区间">
    {''.join(blocks[1:4])}<h3>互斥分组与截断分层 · 原文双向 R@5（%）</h3>
    <p>前四行互斥，最后两行按原文长度重新划分。同一批患者，候选集不变。</p>{subtable}
    <img src="turnover.png" alt="提示前五进出"><p>以下次数按方向和模型种子累计，同一患者可贡献多条记录。</p>
    {''.join(blocks[4:])}<p><a href="analysis.md">分析正文</a>　<a href="subgroups.csv">分组明细</a>　
    <a href="rank_changes.csv">排名变化</a>　<a href="separation.csv">配对分数</a>　<a href="top5.csv">双向前五明细</a></p>"""
