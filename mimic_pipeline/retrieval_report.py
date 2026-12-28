"""Local Step 2 tables, figures and case pages. No images or reports leave outputs/."""
from html import escape
from .portable_images import preview_urls
import numpy as np
import pandas as pd

from .retrieval_analysis import explorer, statistics, plots, interpretation
from .common import LABELS, manifest_path


def film(urls, study, caption):
    label = f'{caption} · {study}'
    if study not in urls:
        return f'<p>{label} · 未找到展示图</p>'
    src = urls[study]
    return (f'<figure><a href="{src}" target="_blank" rel="noopener">'
            f'<img loading="lazy" alt="{label}" src="{src}"></a>'
            f'<figcaption>{label}</figcaption></figure>')


def select_cases(q):
    b = q[(q.method == 'B') & (q.seed == 42) & (q.prompts == 1) & (q.direction == 'I2T')]
    chosen = []
    for ok in [True, False]:
        part = b[(b['rank'] == 1) == ok]
        for mask in [part.low_frequency, part.high_frequency, ~(part.low_frequency | part.high_frequency),
                     part['rank'].between(2, 5), part['rank'] > 10]:
            available = part[~part.index.isin(chosen)]
            subset = available[mask.loc[available.index]]
            chosen.append((subset if len(subset) else available).index[0])
    return b.loc[chosen]


def cases(c, cache, q, dest):
    ids = pd.Index(cache['study_id'])
    frame = pd.read_csv(manifest_path(c)).set_index('study_id').loc[ids]
    lookup = q[(q.seed == 42) & (q.prompts == 1) & (q.direction == 'I2T')].pivot(
        index='query_id', columns='method', values='rank')
    known = (cache['labels'] == 1) & (cache['mask'] == 1)
    names = np.asarray(LABELS)
    tokens = cache['tokens_before_truncation']
    notes = dest/'review.csv'
    reviews = {}
    if notes.exists():
        reviews = {(r.query_id, r.candidate_id): r.note for r in pd.read_csv(notes).dropna().itertuples()}
    rows = []
    for r in select_cases(q).itertuples():
        i, j = ids.get_indexer([r.query_id, r.candidate_id])
        tags = [s for s, flag in [('高频', r.high_frequency), ('低频', r.low_frequency)] if flag]
        note = '同检查，返回报告与正确报告一致。' if i == j else reviews.get((r.query_id, r.candidate_id), '待核对原文')
        rows.append(dict(kind='成功' if i == j else '失败', query_id=r.query_id, candidate_id=r.candidate_id,
            frequency='及'.join(tags) or '无高低频已知阳性', correct_report=frame.report.iloc[i],
            top1_report=frame.report.iloc[j], correct_similarity=r.correct_similarity,
            top1_similarity=r.top1_similarity, report_cosine=float(cache['text_feature'][i] @ cache['text_feature'][j]),
            correct_labels=', '.join(names[known[i]]) or '无已知阳性',
            top1_labels=', '.join(names[known[j]]) or '无已知阳性',
            overlap=', '.join(names[known[i] & known[j]]) or '无', correct_tokens=tokens[i], top1_tokens=tokens[j],
            note=note, **lookup.loc[r.query_id].to_dict()))
    result = pd.DataFrame(rows)
    result.to_csv(dest/'cases.csv', index=False, encoding='utf-8-sig')
    return result


def figures(dest, split, summary, case):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    colors = ['#126969', '#cc5927']
    methods = ['R0','A','B','C','D']
    for freq in [True, False]:
        fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout='constrained')
        for row, direction in enumerate(['I2T', 'T2I']):
            for col, metric in enumerate(['R@5', 'mAP']):
                ax = axes[row, col]
                pairs = [('high_frequency', 1), ('low_frequency', 1)] if freq else [('all', 1), ('all', 5)]
                for k, (group, p) in enumerate(pairs):
                    d = summary[(summary.group == group) & (summary.prompts == p) &
                                (summary.direction == direction)].set_index('method').loc[methods]
                    label = (['High','Low'][k] + f' (n={d.queries.iloc[0]})') if freq else ['Original','5 prompts'][k]
                    ax.bar(np.arange(5)+(k-.5)*.37, d[metric+'_mean']*100, .35,
                           yerr=d[metric+'_std'].fillna(0)*100, color=colors[k], label=label, capsize=3)
                ax.set_xticks(range(5), methods)
                ax.set_title(f'{direction}    {metric} (%)', loc='left')
                ax.spines[['top','right']].set_visible(False)
                ax.set_axisbelow(True)
                ax.grid(axis='y', alpha=.18)
                ax.set_ylim(bottom=0, top=ax.get_ylim()[1]*1.3)
                ax.legend(ncol=2, fontsize=8, frameon=False, loc='upper left')
        title = 'Frequency groups  /  original report' if freq else 'Prompt comparison  /  all queries'
        fig.suptitle(f'{split.upper()}    {title}    ·    mean ± SD across seeds (R0 once)')
        fig.savefig(dest/('frequency.png' if freq else 'prompts.png'), dpi=160)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5), layout='constrained')
    values = case[list('ABCD')].to_numpy(dtype=int)
    ax.imshow(values, cmap='Blues', norm=LogNorm(vmin=1, vmax=500), aspect='auto')
    for (i, j), value in np.ndenumerate(values):
        ax.text(j, i, str(value), ha='center', va='center', color='white' if value>35 else '#102640')
    ax.set_xticks(range(4), list('ABCD'))
    ax.xaxis.tick_top()
    ax.set_yticks(range(10), [f'{i+1:02}   '+('Hit' if i<5 else 'Miss') for i in range(10)])
    ax.axhline(4.5, color='orange', lw=2)
    ax.set_title(f'{split.upper()}   I2T  /  original  /  seed 42     •     Rank (lower is better)     •     Hit at B@1', pad=14)
    fig.savefig(dest/'case_ranks.png', dpi=160)
    plt.close(fig)

def render(c, split, dest, cache, queries, summary, effects, times):
    case = cases(c, cache, queries, dest)
    urls = preview_urls(c, split, dest)
    reverse = queries[(queries.method == 'B') & (queries.seed == 42) & (queries.prompts == 1) &
                      (queries.direction == 'T2I')].set_index('query_id').loc[case.query_id]
    figures(dest, split, summary, case)
    explorer(c, split, dest, cache, queries, case, urls)
    changes, slices, sep = statistics(c, dest, cache, queries)
    plots(dest, split, queries, effects, changes)
    analysis = interpretation(c, split, dest, queries, effects, changes, slices, sep)
    limit = c['text_max_length']
    total = len(cache['study_id'])
    label = '测试集 · 最终报告' if split == 'test' else '验证集 · 开发检查'
    html = [f"""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Step 2 · {label}</title>
    <style>body{{font:16px/1.65 'Microsoft YaHei',sans-serif;color:#19334a;background:#f3f6f7;max-width:1080px;margin:3% auto;padding:16px}}
    h1,h2{{line-height:1.35}} h2{{margin-top:2em;color:#11645f}}article,table{{background:white;border-radius:10px;margin:16px 0}}
    article{{padding:20px;break-inside:avoid}}img,table{{width:100%}}table{{border-collapse:collapse;font-size:14px}}
    th,td{{padding:6px;text-align:center;border-bottom:1px solid #dce4e7}}th{{background:#163d51;color:white}}
    section{{display:grid;grid-template-columns:1fr 1fr;gap:18px}}aside{{background:#e3f3f0;padding:12px}}
    figure{{margin:0}}figure img{{height:330px;object-fit:contain;background:#101820;display:block}}
    figcaption{{padding:6px;background:#e9eff1;text-align:center}}section{{margin:14px 0}}
    @media(max-width:720px){{section{{grid-template-columns:1fr}}}}
    a{{color:#056d6a}}@media print{{body{{font-size:12px}}img{{max-height:70vh;object-fit:contain}}}}</style>
    <h1>Step 2　跨模态检索与评估</h1><p>{label}　·　{total} 名患者　·　26 个设置　·　双向各 {total} 个查询</p>
    <style>.jump{{display:inline-block;background:#006c64;color:white;padding:10px 15px;border-radius:6px;text-decoration:none;margin:6px 8px 12px 0}} table{{display:block;overflow:auto}}thead,tbody{{display:table;width:100%;table-layout:fixed}}th,td{{overflow-wrap:anywhere}}@media(max-width:780px){{thead,tbody{{min-width:800px}}}}</style>
    <a class="jump" href="top5.html?dir=I2T">图搜文 · Top 5 →</a><a class="jump" href="top5.html?dir=T2I">文搜图 · Top 5 →</a>
    <a href="#results">检索总表</a>　<a href="#effects">配对分析</a>　<a href="#cases">十个案例</a>　<a href="query_ranks.csv">逐查询排名</a>
    {analysis}
    <h2 id="results">01　自然频率下的检索性能</h2>
    <p>同检查为唯一相关项，AP = 1 / 正确名次。候选顺序固定，同分优先取靠前项。C、D 使用共享分支。
    下表为百分数，A–D 报告种子 42、43、44 的均值 ± 样本标准差，R0 只运行一次。
    耗时为本次投影、相似度和双向排名及 Top5 提取的总秒数均值（{', '.join(times.device.unique())}），不含主干编码。</p>"""]
    main = summary[summary.group == 'all'].copy()
    for m in ['R@1','R@5','R@10','mAP']:
        main[m] = [f'{100*a:.2f}' + (f' ± {100*b:.2f}' if pd.notna(b) else '')
                   for a,b in zip(main[m+'_mean'], main[m+'_std'])]
    main = main.merge(times.groupby(['method','prompts']).seconds.mean().round(4).reset_index())
    html.append(main[['method','prompts','direction','R@1','R@5','R@10','mAP','seconds']].to_html(index=False))
    html.append("""<img src="prompts.png"><h2>02　高频与低频</h2>
    <p>高频为肺不张、心脏扩大，低频为肺水肿、肺实变。按训练集阳性数划分。多病患者可同时计入两组，候选库始终完整。
    <a href="summary.csv">全部方向、分组及病种指标</a></p><img src="frequency.png">
    <h2 id="effects">03　配对分析</h2><p>固定候选库，先平均方向和种子，再按患者配对重采样 1000 次。
    H1 比较高频增益减低频增益，H2 比较解耦前后，均用原文。H3 比较同一权重下五版本减原文。
    下表为双向 R@5 差值及 95% 区间，单位为百分点。<a href="paired.csv">含 mAP 的完整结果</a></p>""")
    primary = effects[(effects.metric == 'R@5') &
                      (effects.group == np.where(effects.hypothesis == 'H1', 'high-low', 'all'))].copy()
    primary['检索证据'] = ['支持改善' if a>0 else '不支持改善' if b<=0 and d<0 else '证据不足'
                           for a,b,d in zip(primary.lower_95,primary.upper_95,primary.delta)]
    for col in ['delta','lower_95','upper_95']:
        primary[col] = (primary[col]*100).round(3)
    html.append(primary.drop(columns=['valid_draws','metric']).to_html(index=False))
    html.append(f"""<p>H2 完整结论还需结合第五组几何分析。固定预算消融使用独立缓存，单列于第三组交付。
    与历史记录相比，{(queries['rank']!=queries.source_rank).sum()} 条名次有变化，
    其中 {( (queries['rank']<=5)!=(queries.source_rank<=5) ).sum()} 条改变 R@5 命中状态。
    <a href="ranking_changes.csv">查看重算差异</a></p>
    <h2 id="cases">04　同一查询在四个模型中的排名</h2>
    <p>以 B、种子 42、原文 I2T 的 Top1 是否命中区分成功和失败。按低频、高频、其他、近失和远失优先选未重复样本，不足时按索引补足。
    案例用于解释现象，不估计总体错误率。标签仅含五病种已知阳性。下方另用正确报告反向检索胸片，两个方向分别判断命中。
    {'点击胸片查看包内展示图。' if urls else '未加载本地胸片。'}</p>
    <img src="case_ranks.png"><p>图文分数取 B 的余弦相似度，报告间余弦取冻结文本特征。
    原文长度超过 {limit} 表示截断。难负样本只用于训练，A/B 排名变化不能单独证明排斥导致错误。</p>""")
    for i, r in enumerate(case.itertuples(), 1):
        rev = reverse.loc[r.query_id]
        hit = rev.candidate_id == r.query_id
        html.append(f"""<article><h3>{i:02}　图搜文{r.kind} · {r.frequency}　检查 {r.query_id}</h3>
        <a href="top5.html?id={r.query_id}&amp;dir=I2T">图搜文前五</a>　<a href="top5.html?id={r.query_id}&amp;dir=T2I">文搜图前五</a>
        <section>{film(urls, r.query_id, '图搜文查询图 / 正确胸片')}
        {film(urls, rev.candidate_id, '文搜图 Top1 · ' + ('命中' if hit else '未命中'))}</section>
        <p>文搜图 · 使用下方正确报告查询，正确胸片排名 #{int(rev['rank'])}，Top1 余弦 {rev.top1_similarity:.4f}，正确项余弦 {rev.correct_similarity:.4f}。</p>
        <b>图搜文 · 正确报告排名</b>　
        <b>A #{r.A}　 B #{r.B}　 C #{r.C}　 D #{r.D}</b>　共同阳性 {r.overlap}　报告间余弦 {r.report_cosine:.4f}<section>""")
        for title, text, score, tags, length in [
                ('正确报告', r.correct_report, r.correct_similarity, r.correct_labels, r.correct_tokens),
                (f'Top1 · {r.candidate_id}', r.top1_report, r.top1_similarity, r.top1_labels, r.top1_tokens)]:
            html.append(f'<div><h4>{title}　{score:.4f}</h4>{tags}<br>{length} tokens · {"截断" if length>limit else "未截断"}<p>{escape(text)}</p></div>')
        delta = r.A - r.B
        change = f'前进 {delta} 名' if delta>0 else f'后退 {-delta} 名' if delta<0 else '名次不变'
        reason = '至少一份报告截断，无法据此确定其影响。' if max(r.correct_tokens,r.top1_tokens)>limit else '两份报告均未截断，可排除原文长度截断。'
        detail = f'从 A 到 B，正确项{change}。{reason}' if r.kind=='失败' else ''
        html.append(f'</section><aside>{escape(r.note)} {detail}</aside></article>')
    (dest/'index.html').write_text(''.join(html)+'</html>', encoding='utf-8')
