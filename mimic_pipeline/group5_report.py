"""Read-only Group 5 reporting from explicitly mapped, already computed results."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
METHODS = ['R0', 'A', 'B', 'C', 'D']
ACTIVE = dict(R0='base', A='ordinary', B='ordinary', C='shared', D='shared')
BRANCHES = [('R0', 'base'), ('A', 'ordinary'), ('B', 'ordinary'),
            ('C', 'shared'), ('C', 'private'), ('D', 'shared'), ('D', 'private')]
NAMES = ['R0', 'A', 'B', 'C共享', 'C私有', 'D共享', 'D私有']
METRICS = ['R@1', 'R@5', 'R@10', 'mAP']


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique_row(frame, **keys):
    keep = pd.Series(True, index=frame.index)
    for key, value in keys.items():
        keep &= frame[key].eq(value)
    rows = frame.loc[keep]
    require(len(rows) == 1, f'Expected one row: {keys}; found {len(rows)}')
    return rows.iloc[0]


def active(frame):
    return frame.loc[frame.branch.eq(frame.method.map(ACTIVE))]


def mean_std(row, column, scale=1, digits=3):
    mean, std = row[column + '_mean'] * scale, row[column + '_std'] * scale
    return f'{mean:.{digits}f}' if pd.isna(std) else f'{mean:.{digits}f} ± {std:.{digits}f}'


def bidirectional_summary(metrics):
    require(set(metrics.direction) == {'I2T', 'T2I'}, 'Missing retrieval direction')
    keys = ['method', 'seed', 'prompts', 'group']
    require(not metrics.duplicated(keys + ['direction']).any(), 'Duplicate metric setting')
    require(metrics.groupby(keys, dropna=False).size().eq(2).all(), 'Unpaired directions')
    paired = metrics.groupby(keys, dropna=False, sort=False)[METRICS].mean().reset_index()
    stats = paired.groupby(['method', 'prompts', 'group'], sort=False)[METRICS].agg(['mean', 'std'])
    stats.columns = ['_'.join(pair) for pair in stats.columns]
    return stats.reset_index()


def validate_queries(queries, prompt_pairs, index):
    require(queries.split.eq('val').all(), 'Query table is not exclusively val')
    require(prompt_pairs.split.eq('val').all(), 'Prompt table is not exclusively val')
    require(index.study_id.is_unique and index.patient_id.is_unique, 'Duplicate validation identity')
    ids = set(index.study_id)
    settings = ['method', 'seed', 'prompts', 'direction']
    keys = settings + ['query_id']
    require(not queries.duplicated(keys).any(), 'Duplicate query setting')
    for _, part in queries.groupby(settings, dropna=False):
        require(set(part.query_id) == ids, 'Incomplete validation candidate/query set')
    expected = index.set_index('study_id').patient_id
    require(queries.patient_id.eq(queries.query_id.map(expected)).all(), 'Patient ID mismatch')
    np.testing.assert_allclose(queries.AP, 1 / queries['rank'], atol=1e-12, rtol=0)
    for prompts in (1, 5):
        query = queries[queries.prompts == prompts]
        match_keys = ['method', 'seed', 'direction', 'query_id']
        joined = prompt_pairs.merge(query, on=match_keys, suffixes=('_pair', '_query'),
                                    validate='one_to_one')
        require(len(joined) == len(prompt_pairs) == len(query), 'Incomplete prompt/query alignment')
        np.testing.assert_array_equal(joined[f'rank_{prompts}'], joined['rank'])
        # Group 5 recomputation and Step2 float32 dot products differ below 1e-6.
        np.testing.assert_allclose(joined[f'paired_dist_{prompts}'],
                                   1 - joined.correct_similarity, atol=1e-6, rtol=0)


def interval_text(row):
    return f'{100 * row.delta:+.2f} [{100 * row.lower_95:+.2f}, {100 * row.upper_95:+.2f}]'


class Report:
    def __init__(self, manifest, destination):
        self.destination = destination
        self.figures = destination / 'figures'
        self.tables = destination / 'tables'
        self.figures.mkdir(parents=True, exist_ok=True)
        self.tables.mkdir(exist_ok=True)
        self.hashes = {}
        self.manifest = json.loads(manifest.read_text(encoding='utf-8'))
        self.track(manifest)
        self.paths = {key: ROOT / value for key, value in self.manifest.items() if key != 'cases'}
        self.geo = {}
        for path in sorted(self.paths['geometry'].glob('*.csv')):
            self.geo[path.stem] = self.csv(path)
        self.val = self.csv(self.paths['val_index'])
        self.test = self.csv(self.paths['test_index'])
        self.queries = self.csv(self.paths['val_queries'])
        self.top5 = self.csv(self.paths['val_top5'])
        self.metrics = self.csv(self.paths['test_metrics'])
        self.summary = self.csv(self.paths['test_summary'])
        self.paired = self.csv(self.paths['test_paired'])
        self.track(self.paths['test_analysis'])
        self.labels = self.json(self.paths['label_names'])
        self.groups = self.json(self.paths['frequency_groups'])
        self.audit = self.json(self.paths['geometry'] / 'audit.json')
        self.g = self.geo['geometry_summary']
        self.original = self.g[self.g.prompts == 1]
        self.test_bidir = bidirectional_summary(self.metrics)
        self.validate()
        self.table_frames = {}

    def track(self, path):
        self.hashes[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()

    def csv(self, path):
        self.track(path)
        return pd.read_csv(path, encoding='utf-8-sig')

    def json(self, path):
        self.track(path)
        return json.loads(path.read_text(encoding='utf-8-sig'))

    def validate(self):
        require(len(self.geo) == 13, 'Expected the 13 original Step3 CSV files')
        require(self.metrics.split.eq('test').all(), 'Metrics file must contain test only')
        require(len(self.val) == len(self.test) == 500, 'Expected 500 studies in each split')
        require(self.val.split.eq('val').all() and self.test.split.eq('test').all(), 'Index split mismatch')
        require(not set(self.val.patient_id) & set(self.test.patient_id), 'Patient leakage across splits')
        positive = ((np.array([json.loads(x) for x in self.val.labels]) == 1) &
                    (np.array([json.loads(x) for x in self.val['mask']]) == 1))
        for name, members in {**{name: [name] for name in self.labels}, **self.groups}.items():
            keep = positive[:, [self.labels.index(label) for label in members]].any(axis=1)
            reference = unique_row(self.geo['class_distances_summary'], method='R0',
                                   modality='image', group=name)
            require(keep.sum() == reference.positive_samples_mean, f'Label count mismatch: {name}')
        validate_queries(self.queries, self.geo['h3_query_distance_rank'], self.val)
        digest = hashlib.sha256(self.paths['val_queries'].read_bytes()).hexdigest()
        require(digest == self.audit['step2_sha256']['query_ranks.csv'], 'Step3 query fingerprint mismatch')
        require(len(self.queries) == 26000, 'Expected 26,000 validation direction/query records')
        keys = ['method', 'seed', 'prompts', 'direction', 'query_id']
        joined = self.queries.merge(self.top5, on=keys, validate='one_to_one', suffixes=('_q', '_t'))
        require(len(joined) == len(self.queries) == len(self.top5), 'Top5 key mismatch')
        for col in ['rank'] + [f'top{i}_id' for i in range(1, 6)]:
            np.testing.assert_array_equal(joined[col + '_q'], joined[col + '_t'])
        computed = self.metrics.groupby(['method', 'prompts', 'direction', 'group'])[METRICS].agg(['mean', 'std'])
        computed.columns = ['_'.join(c) for c in computed.columns]
        supplied = self.summary.set_index(['method', 'prompts', 'direction', 'group'])
        require(set(computed.index) == set(supplied.index), 'Test summary settings differ')
        np.testing.assert_allclose(computed, supplied.loc[computed.index, computed.columns],
                                   atol=1e-12, equal_nan=True)
        require(self.paired.valid_draws.eq(1000).all(), 'Incomplete bootstrap draws')
        for row in self.paired.itertuples():
            if ' 5-1' in row.comparison:
                method = row.comparison.split()[0]
                before = unique_row(self.test_bidir, method=method, prompts=1, group=row.group)
                after = unique_row(self.test_bidir, method=method, prompts=5, group=row.group)
                delta = after[row.metric + '_mean'] - before[row.metric + '_mean']
            else:
                a, b = row.comparison.split('-')
                def difference(group):
                    after = unique_row(self.test_bidir, method=a, prompts=1, group=group)
                    before = unique_row(self.test_bidir, method=b, prompts=1, group=group)
                    return after[row.metric + '_mean'] - before[row.metric + '_mean']
                delta = (difference('high_frequency') - difference('low_frequency')
                         if row.group == 'high-low' else difference(row.group))
            np.testing.assert_allclose(delta, row.delta, atol=1e-12, rtol=0)
        for key, part in self.geo['geometry_by_seed'].groupby(['method', 'branch', 'prompts']):
            supplied = unique_row(self.g, **dict(zip(['method', 'branch', 'prompts'], key)))
            for column in ['alignment_squared_l2', 'paired_cosine_distance', 'modality_gap']:
                np.testing.assert_allclose(part[column].mean(), supplied[column + '_mean'], atol=1e-12)
        for setting, part in self.geo['svd_curves'].groupby(
                ['method', 'training_seed', 'branch', 'prompts', 'modality'], dropna=False):
            power = part.singular_value.to_numpy() ** 2
            np.testing.assert_allclose(np.cumsum(power) / power.sum(), part.cumulative_energy, atol=1e-12)

    def table(self, name, data):
        frame = pd.DataFrame(data)
        self.table_frames[name] = frame
        frame.to_csv(self.tables / (name + '.csv'), index=False, encoding='utf-8-sig')

    def make_tables(self):
        overall, spectral = [], []
        for (method, branch), name in zip(BRANCHES, NAMES):
            row = unique_row(self.original, method=method, branch=branch)
            overall.append({'方法/分支': name,
                            'Alignment': mean_std(row, 'alignment_squared_l2'),
                            '配对余弦距离': mean_std(row, 'paired_cosine_distance'),
                            '模态间隙': mean_std(row, 'modality_gap'),
                            '图像Uniformity': mean_std(row, 'image_uniformity'),
                            '文本Uniformity': mean_std(row, 'text_uniformity')})
            for modality, label in [('image', '图像'), ('text', '文本')]:
                spectral.append({'方法/分支': name, '模态': label,
                                 '前10维能量(%)': mean_std(row, modality + '_energy_top10', 100, 2),
                                 '前50维能量(%)': mean_std(row, modality + '_energy_top50', 100, 2),
                                 '90%能量维数': mean_std(row, modality + '_dimensions_90', digits=2),
                                 '有效秩': mean_std(row, modality + '_effective_rank', digits=2),
                                 '每维std均值': mean_std(row, modality + '_mean_dimension_std', digits=5),
                                 'std<0.001维数': mean_std(row, modality + '_collapsed_dims_1e3', digits=1)})
        self.table('geometry', overall)
        self.table('spectral', spectral)
        classes = self.geo['class_distances_summary']
        composition = []
        for row in classes[(classes.method == 'R0') & (classes.modality == 'image')].itertuples():
            composition.append({'类别/分组': row.group, '阳性检查数': int(row.positive_samples_mean),
                                '类内对数': int(row.within_pairs_mean), '类间对数': int(row.between_pairs_mean),
                                '多病比例(%)': f'{100 * row.comorbidity_fraction_mean:.1f}'})
        self.table('composition', composition)
        distance_rows = []
        for _, row in active(classes).iterrows():
            distance_rows.append({'方法': row.method, '分组': row['group'], '模态': row.modality,
                                  '类内距离': mean_std(row, 'within_cosine_distance'),
                                  '类间距离': mean_std(row, 'between_cosine_distance'),
                                  '类内/类间': mean_std(row, 'within_between_ratio')})
        self.table('class_distances', distance_rows)
        self.table('class_high_low', [r for r in distance_rows if r['分组'] in
                                     ['high_frequency', 'low_frequency']])
        h1 = self.geo['h1_class_distance_deltas']
        self.table('h1_deltas', [{
            '对照': row.comparison, '模态': row.modality, '分组': row['group'],
            'Δ类内距离': mean_std(row, 'delta_within_cosine_distance'),
            'Δ类间距离': mean_std(row, 'delta_between_cosine_distance'),
            'Δ距离比': mean_std(row, 'delta_within_between_ratio'),
            'val ΔR@5(百分点)': mean_std(row, 'delta_bidir_R@5', 100, 2)}
            for _, row in h1[h1['group'].isin(['high_frequency', 'low_frequency'])].iterrows()])
        h2 = self.geo['shared_private_comparison']
        self.table('h2_deltas', [{
            '对照': row.comparison, 'ΔAlignment': mean_std(row, 'alignment_squared_l2'),
            'Δ模态间隙': mean_std(row, 'modality_gap'),
            'Δ图像均匀性': mean_std(row, 'image_uniformity'),
            'Δ文本均匀性': mean_std(row, 'text_uniformity'),
            'Δ图像有效秩': mean_std(row, 'image_effective_rank'),
            'Δ文本有效秩': mean_std(row, 'text_effective_rank')}
            for _, row in h2[(h2.row_type == 'delta') & h2.comparison.isin(['C_shared - A', 'D_shared - B'])].iterrows()])
        h3 = self.geo['h3_prompt_geometry']
        self.table('h3_geometry', [{
            '方法': row.method,
            'Δ配对距离': mean_std(row, 'delta_5_minus_1_paired_cosine_distance', digits=5),
            'Δ文本均匀性': mean_std(row, 'delta_5_minus_1_text_uniformity', digits=4),
            'Δ文本有效秩': mean_std(row, 'delta_5_minus_1_text_effective_rank'),
            'Δ模态间隙': mean_std(row, 'delta_5_minus_1_modality_gap', digits=4),
            'val ΔR@5(百分点)': mean_std(row, 'delta_R@5', 100, 2)}
            for _, row in h3.iterrows()])
        self.table('h3_correlations', [{
            '方法': row.method, '方向': row.direction, '记录数': row.n,
            'Spearman ρ': f'{row.spearman_dist_vs_delta_rank:.3f}',
            '距离缩小(%)': f'{100 * row.frac_dist_decreased:.1f}',
            '排名改善(%)': f'{100 * row.frac_rank_improved:.1f}',
            '距离缩小时排名改善(%)': f'{100 * row.frac_rank_improved_given_closer:.1f}'}
            for row in self.geo['h3_query_correlation_summary'].itertuples()])
        effects = []
        for row in self.paired.itertuples():
            effects.append({'假设': row.hypothesis, '对照': row.comparison, '指标': row.metric,
                            '分组': row.group, '差值及95%区间(百分点)': interval_text(row)})
        self.table('test_effects', effects)
        self.table('test_primary', [row for row in effects if row['指标'] == 'R@5' and
                                   (row['分组'] == 'high-low' or
                                    row['假设'] in ['H2', 'H3'] and row['分组'] == 'all')])
        for hypothesis in ['H1', 'H2', 'H3']:
            self.table('test_' + hypothesis.lower(), [
                row for row in effects if row['假设'] == hypothesis and
                (row['指标'] == 'R@5' if hypothesis == 'H1' else row['分组'] == 'all')])
        self.table('test_retrieval', [{
            '方法': row.method, '提示数量': row.prompts, '分组': row['group'],
            **{key + '(%)': mean_std(row, key, 100, 2) for key in METRICS}}
            for _, row in self.test_bidir[self.test_bidir['group'].isin(
                ['all', 'high_frequency', 'low_frequency'])].iterrows()])
        self.table('val_retrieval', [{
            '方法': row.method, '提示数量': row.prompts,
            '双向R@5(%)': mean_std(row, 'all_bidir_R@5', 100, 2),
            '双向mAP(%)': mean_std(row, 'all_bidir_mAP', 100, 2)}
            for _, row in self.geo['geometry_retrieval_summary'].iterrows()])

    def save(self, fig, name, note):
        fig.text(.5, .012, note, ha='center', va='bottom', fontsize=8)
        fig.tight_layout(rect=(0, .06, 1, .94))
        for extension in ['png', 'pdf']:
            fig.savefig(self.figures / f'{name}.{extension}', dpi=220)
        plt.close(fig)

    def setup_plotting(self):
        system_cjk = Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
        if system_cjk.is_file():
            font_manager.fontManager.addfont(system_cjk)
        matches = [f for f in font_manager.fontManager.ttflist if 'Noto Sans CJK' in f.name]
        require(bool(matches), 'A CJK font is required (for example Noto Sans CJK)')
        plt.rcParams.update({'font.family': matches[0].name, 'axes.unicode_minus': False,
                             'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                             'pdf.fonttype': 42})
        self.colors = dict(zip(METHODS, plt.get_cmap('tab10').colors[:5]))

    def plot_geometry(self):
        rows = active(self.original).set_index('method').loc[METHODS]
        fig, axes = plt.subplots(2, 3, figsize=(13, 7))
        for ax, metric, title in zip(axes.flat,
                ['alignment_squared_l2', 'paired_cosine_distance', 'modality_gap',
                 'image_uniformity', 'text_uniformity', 'text_effective_rank'],
                ['Alignment（越低越接近）', '配对余弦距离', '模态间隙',
                 '图像 Uniformity（越低越分散）', '文本 Uniformity', '文本有效秩']):
            for x, method in enumerate(METHODS):
                row = rows.loc[method]
                ax.bar(x, row[metric + '_mean'], color=self.colors[method], alpha=.8)
                if pd.notna(row[metric + '_std']):
                    ax.errorbar(x, row[metric + '_mean'], yerr=row[metric + '_std'], color='black', capsize=3)
            ax.set(xticks=range(5), xticklabels=METHODS, title=title)
        fig.suptitle('原文检索分支的整体几何')
        self.save(fig, '01_geometry', 'val n=500；配对距离用全部500对，Uniformity抽样10000对，抽样种子42；A–D训练种子42/43/44，误差线为样本SD；R0单次')

    def plot_spectrum(self):
        data = active(self.geo['svd_curves'])
        data = data[data.prompts == 1]
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        for i, modality in enumerate(['image', 'text']):
            for method in METHODS:
                part = data[(data.method == method) & (data.modality == modality)]
                stats = part.groupby('component')[['singular_value', 'cumulative_energy']].agg(['mean', 'std']).iloc[:50]
                for j, metric in enumerate(['singular_value', 'cumulative_energy']):
                    ax = axes[i, j]
                    avg, sd = stats[(metric, 'mean')], stats[(metric, 'std')]
                    ax.plot(stats.index, avg, label=method, color=self.colors[method])
                    if sd.notna().all():
                        ax.fill_between(stats.index, avg-sd, avg+sd, color=self.colors[method], alpha=.12)
            axes[i, 0].set(yscale='log', ylabel='奇异值（log）', title=modality + '：前50个奇异值')
            axes[i, 1].axhline(.9, color='grey', ls='--', lw=1)
            axes[i, 1].set(ylabel='奇异值平方累计能量', ylim=(0, 1.03), title=modality + '：前50维累计能量')
            for ax in axes[i]:
                ax.set_xlabel('主成分序号')
                ax.legend(fontsize=8)
        fig.suptitle('中心化特征的奇异值谱与累计能量')
        self.save(fig, '02_spectrum', 'val n=500，全部500对；原文；训练种子42/43/44均值±SD，R0单次；几何抽样种子42（SVD本身不抽样）')

    def plot_private(self):
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        for i, modality in enumerate(['image', 'text']):
            for j, metric in enumerate(['mean_dimension_std', 'collapsed_dims_1e3']):
                ax = axes[i, j]
                for x, (method, branch) in enumerate(BRANCHES):
                    row = unique_row(self.original, method=method, branch=branch)
                    col = modality + '_' + metric
                    val, sd = row[col + '_mean'], row[col + '_std']
                    ax.bar(x, val, color=self.colors[method], alpha=.5 if branch == 'private' else .9)
                    if pd.notna(sd):
                        ax.errorbar(x, val, yerr=sd, color='black', capsize=2)
                    if j == 1:
                        ax.text(x, val + 3, f'{val:.0f}', ha='center', fontsize=9)
                ax.set(xticks=range(7), xticklabels=NAMES, title=f'{modality}：' +
                       ('平均每维标准差' if j == 0 else 'std < 0.001 的维数'))
                if j == 0:
                    ax.set_yscale('log')
                else:
                    ax.set_ylim(0, 280)
        fig.suptitle('共享与私有分支的方差统计')
        self.save(fig, '03_private', 'val n=500，全部500对；原文；训练种子42/43/44均值±SD，R0单次；R0为512维，其余256维；几何种子42')

    def plot_classes(self):
        data = active(self.geo['class_distances_summary'])
        fig, axes = plt.subplots(2, 3, figsize=(14, 8))
        cols = ['within_cosine_distance', 'between_cosine_distance', 'within_between_ratio']
        for i, modality in enumerate(['image', 'text']):
            for j, (col, title) in enumerate(zip(cols, ['类内距离', '类间距离', '类内/类间比'])):
                ax = axes[i, j]
                for offset, group, label in [(-.18, 'high_frequency', '高频'), (.18, 'low_frequency', '低频')]:
                    rows = data[(data.modality == modality) & (data['group'] == group)].set_index('method').loc[METHODS]
                    x = np.arange(5) + offset
                    ax.bar(x, rows[col + '_mean'], width=.34, label=label, alpha=.85)
                    keep = rows[col + '_std'].notna()
                    ax.errorbar(x[keep], rows.loc[keep, col + '_mean'], yerr=rows.loc[keep, col + '_std'],
                                fmt='none', color='black', capsize=2)
                ax.set(xticks=range(5), xticklabels=METHODS, title=f'{modality}：{title}')
                ax.legend()
        fig.suptitle('高低频分组的类别距离（组间允许共病重叠）')
        self.save(fig, '04_class_distances', 'val n=500，全部符合标签条件的无序样本对（对数见表）；原文；训练种子42/43/44均值±SD；几何种子42')
        data = self.geo['h1_class_distance_deltas']
        fig, axes = plt.subplots(2, 3, figsize=(14, 8))
        positions = [('B - A', 'high_frequency'), ('B - A', 'low_frequency'),
                     ('D - C', 'high_frequency'), ('D - C', 'low_frequency')]
        for i, modality in enumerate(['image', 'text']):
            for j, col in enumerate(cols):
                ax = axes[i, j]
                rows = [unique_row(data, comparison=c, group=g, modality=modality) for c, g in positions]
                ax.bar(range(4), [r['delta_'+col+'_mean'] for r in rows], color=['#4477aa', '#ee8844']*2)
                ax.errorbar(range(4), [r['delta_'+col+'_mean'] for r in rows],
                            yerr=[r['delta_'+col+'_std'] for r in rows], fmt='none', color='black', capsize=3)
                ax.axhline(0, color='grey', lw=1)
                ax.set(xticks=range(4), xticklabels=['B−A 高频', 'B−A 低频', 'D−C 高频', 'D−C 低频'],
                       title=f'{modality}：Δ' + ['类内距离', '类间距离', '距离比'][j])
                ax.tick_params(axis='x', labelsize=8)
        fig.suptitle('H1：同种子配对后的类别距离差值')
        self.save(fig, '05_h1_deltas', 'val n=500；原文；使用全部合格样本对；训练种子42/43/44配对差值的均值±SD；几何种子42')

    def plot_diseases(self):
        data = active(self.geo['class_distances_summary'])
        fig, axes = plt.subplots(2, 3, figsize=(14, 8))
        columns = ['within_cosine_distance', 'between_cosine_distance', 'within_between_ratio']
        labels = ['肺不张', '心脏扩大', '肺实变', '肺水肿', '胸腔积液']
        for i, modality in enumerate(['image', 'text']):
            for j, (column, title) in enumerate(zip(columns, ['类内距离', '类间距离', '类内/类间比'])):
                ax = axes[i, j]
                for offset, method in enumerate(METHODS):
                    rows = data[(data.method == method) & (data.modality == modality) &
                                data['group'].isin(self.labels)].set_index('group').loc[self.labels]
                    x = np.arange(5) + (offset - 2) * .13
                    ax.plot(x, rows[column + '_mean'], 'o', color=self.colors[method], label=method, ms=4)
                    keep = rows[column + '_std'].notna()
                    ax.errorbar(x[keep], rows.loc[keep, column + '_mean'],
                                yerr=rows.loc[keep, column + '_std'],
                                fmt='none', color=self.colors[method], alpha=.65, capsize=2)
                ax.set(xticks=range(5), xticklabels=labels, title=f'{modality}：{title}')
                ax.tick_params(axis='x', labelsize=8)
                ax.legend(fontsize=8, ncol=3)
        fig.suptitle('五病种的类内、类间距离与距离比')
        self.save(fig, '11_disease_distances',
                  'val n=500；全部合格无序样本对，分病种对数见表；原文；训练种子42/43/44均值±SD，R0单次；几何种子42')

    def plot_dimension_std(self):
        rows = []
        for method, branch in BRANCHES:
            for seed in ([None] if method == 'R0' else [42, 43, 44]):
                folder = 'frozen' if seed is None else f'seed_{seed}'
                for modality in ['image', 'text']:
                    source = self.paths['old_geometry'] / method / folder / branch / f'{modality}_dimension_std.csv'
                    values = self.csv(source).dimension_std.to_numpy()
                    geometry = self.geo['geometry_by_seed']
                    keep = geometry.training_seed.isna() if seed is None else geometry.training_seed.eq(seed)
                    reference = unique_row(geometry[keep], method=method, branch=branch, prompts=1)
                    require(len(values) == reference.dimension, f'Dimension mismatch: {source}')
                    require(np.isfinite(values).all() and (values >= 0).all(), f'Invalid std: {source}')
                    np.testing.assert_allclose(values.mean(), reference[modality + '_mean_dimension_std'],
                                               atol=1e-7, rtol=0)
                    rows.extend({'method': method, 'branch': branch, 'training_seed': seed,
                                 'modality': modality, 'dimension': i + 1, 'std': value}
                                for i, value in enumerate(values))
        self.table('per_dimension_std', rows)
        data = self.table_frames['per_dimension_std']
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        for i, modality in enumerate(['image', 'text']):
            for j, method in enumerate(['C', 'D']):
                ax = axes[i, j]
                for branch, color in [('shared', '#4477aa'), ('private', '#cc6677')]:
                    part = data[(data.method == method) & (data.modality == modality) &
                                (data.branch == branch) & (data.training_seed == 42)]
                    ax.plot(part.dimension, part['std'], color=color, lw=1, label=branch)
                ax.axhline(.001, ls='--', color='grey', lw=1, label='std=0.001')
                ax.set(title=f'{method} / {modality}', xlabel='特征维度', ylabel='跨样本标准差', yscale='log')
                ax.legend(fontsize=8)
        fig.suptitle('C/D共享与私有分支的逐维标准差')
        self.save(fig, '12_dimension_std',
                  'val n=500，全部500个检查；原文；训练种子42，展示全部256维；几何种子42；全模型、三种子逐维数值见附件')

    def plot_tsne(self):
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        handles = []
        for ax, (method, branch), name in zip(axes.flat, BRANCHES, NAMES):
            folder = 'frozen' if method == 'R0' else 'seed_42'
            root = self.paths['old_geometry'] / method / folder / branch
            frame = self.csv(root / 'joint_tsne.csv')
            metadata = self.json(root / 'metrics.json')
            require(metadata['seed'] == 42 and metadata['split'] == 'val', 'Unexpected t-SNE metadata')
            require(len(frame) == 1000 and set(frame.study_id) == set(self.val.study_id), 't-SNE subset mismatch')
            require(not frame.duplicated(['study_id', 'modality']).any(), 'Duplicate t-SNE point')
            require(set(frame.modality) == {'image', 'text'}, 'Missing t-SNE modality')
            for label in [-1, 0, 1, 2, 3, 4]:
                color = plt.get_cmap('tab10')(label + 1)
                for modality, marker in [('image', 'o'), ('text', '^')]:
                    part = frame[(frame.modality == modality) & (frame.first_known_positive_class == label)]
                    ax.scatter(part.x, part.y, color=color, marker=marker, s=7, alpha=.5, rasterized=True)
            ax.set(title=name, xticks=[], yticks=[])
        axes.flat[-1].axis('off')
        for label in [-1, 0, 1, 2, 3, 4]:
            handles.append(Line2D([], [], marker='o', ls='', color=plt.get_cmap('tab10')(label+1),
                                  label='无已知阳性' if label == -1 else self.labels[label]))
        handles.extend([Line2D([], [], marker=m, ls='', color='black', label=n)
                        for m, n in [('o', '图像'), ('^', '文本')]])
        axes.flat[-1].legend(handles=handles, loc='center', fontsize=9)
        fig.suptitle('联合 PCA→t-SNE：每面板独立坐标，不跨图比较绝对位置')
        self.save(fig, '06_tsne', 'val n=500，抽取500对/1000点；原文；训练种子42（R0冻结），降维种子42；颜色取首个已知阳性，多病未全部编码；复用既有坐标')

    def plot_association(self):
        data = self.geo['geometry_retrieval_aligned']
        data = data[data.prompts == 1]
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.8))
        for ax, col, label in zip(axes, ['alignment_squared_l2', 'text_uniformity', 'text_effective_rank'],
                                 ['Alignment', '文本 Uniformity', '文本有效秩']):
            for method in METHODS:
                part = data[data.method == method]
                ax.scatter(part[col], part['all_bidir_R@5']*100, color=self.colors[method], label=method, s=45)
            ax.set(xlabel=label, ylabel='val 双向 R@5 (%)')
            ax.legend()
        fig.suptitle('几何与检索：同模型、同训练种子对齐的13个设置')
        self.save(fig, '07_geometry_retrieval', 'val n=500，全部500对；原文；R0单次、A–D各训练种子42/43/44；Uniformity抽样10000对，种子42')

    def plot_h3(self):
        pairs = self.geo['h3_query_distance_rank']
        correlations = self.geo['h3_query_correlation_summary']
        fig, axes = plt.subplots(1, 5, figsize=(17, 4.8))
        for ax, method in zip(axes, METHODS):
            part = pairs[pairs.method == method]
            for direction, color in [('I2T', '#4477aa'), ('T2I', '#cc6677')]:
                d = part[part.direction == direction]
                ax.scatter(d.delta_paired_dist, d.delta_rank, s=5, alpha=.2, color=color,
                           label=direction, rasterized=True)
            row = unique_row(correlations, method=method, direction='BOTH')
            ax.axhline(0, color='grey', lw=.7)
            ax.axvline(0, color='grey', lw=.7)
            ax.set(title=f'{method}: ρ={row.spearman_dist_vs_delta_rank:.3f}\n记录数={int(row.n)}',
                   xlabel='Δ配对余弦距离（5−1）', ylabel='Δ排名（负值为改善）')
        axes[0].legend(fontsize=8)
        fig.suptitle('H3：单查询距离差与排名差；左下=距离变近且排名改善')
        self.save(fig, '08_h3_distance_rank', 'val n=500；500例×13个模型/种子设置×2个方向，共13000条配对记录；全部展示；训练种子42/43/44，几何种子42')
        h3 = self.geo['h3_prompt_geometry'].set_index('method').loc[METHODS]
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.8))
        cols = ['text_uniformity', 'text_effective_rank', 'modality_gap']
        for ax, col, label in zip(axes, cols, ['Δ文本 Uniformity', 'Δ文本有效秩', 'Δ模态间隙']):
            key = 'delta_5_minus_1_' + col
            for i, method in enumerate(METHODS):
                row = h3.loc[method]
                ax.bar(i, row[key+'_mean'], color=self.colors[method])
                if pd.notna(row[key+'_std']):
                    ax.errorbar(i, row[key+'_mean'], yerr=row[key+'_std'], color='black', capsize=3)
            ax.axhline(0, color='grey', lw=.7)
            ax.set(title=label, xticks=range(5), xticklabels=METHODS)
        fig.suptitle('H3：五版本−原文的文本几何变化')
        self.save(fig, '09_h3_geometry', 'val n=500，全部500配对；Uniformity抽样10000对、种子42；同训练种子配对差均值±SD，R0单次')

    def plot_intervals(self):
        fig, axes = plt.subplots(1, 3, figsize=(14, 5))
        for ax, hyp, group in zip(axes, ['H1', 'H2', 'H3'], ['high-low', 'all', 'all']):
            rows = self.paired[(self.paired.hypothesis == hyp) & (self.paired.metric == 'R@5') &
                               (self.paired['group'] == group)]
            for i, row in enumerate(rows.itertuples()):
                ax.plot([100*row.lower_95, 100*row.upper_95], [i, i], color='#4477aa', lw=2)
                ax.scatter(100*row.delta, i, color='#cc6677', zorder=3)
            ax.axvline(0, color='grey', ls='--')
            ax.set(yticks=range(len(rows)), yticklabels=rows.comparison,
                   xlabel='双向 R@5 差值（百分点）',
                   title=hyp + ('：高频增益−低频增益' if hyp == 'H1' else '：整体检索'))
            ax.invert_yaxis()
        fig.suptitle('最终假设证据：固定测试候选库的患者配对区间')
        self.save(fig, '10_test_intervals', 'test n=500；患者配对bootstrap 1000次，随机种子42；固定候选库和训练种子42/43/44，R0单次；95%区间不包含重训练不确定性')

    def make_cases(self):
        evidence = []
        index = self.val.set_index('study_id')
        for case in self.manifest['cases']:
            hypothesis, query = case['hypothesis'], case['query_id']
            image_path = ROOT / case['image']
            self.track(image_path)
            settings = [('B', 1), ('B', 5)] if hypothesis == 'H3' else [(m, 1) for m in 'ABCD']
            case_rows = []
            for method, prompts in settings:
                row = unique_row(self.queries, method=method, seed=42, prompts=prompts,
                                 direction='I2T', query_id=query)
                evidence.append({'hypothesis': hypothesis, 'query_id': query, 'method': method,
                                 'prompts': prompts, 'seed': 42, 'direction': 'I2T',
                                 'rank': int(row['rank']), 'paired_distance': 1-row.correct_similarity,
                                 'correct_similarity': row.correct_similarity,
                                 'top1_id': int(row.top1_id), 'top1_similarity': row.top1_score,
                                 'top5_ids': [int(row[f'top{k}_id']) for k in range(1, 6)],
                                 'correct_report': index.loc[query, 'report'],
                                 'top1_report': index.loc[int(row.top1_id), 'report']})
                case_rows.append({'设置': f'{method}/提示{prompts}', '正确项排名': int(row['rank']),
                                  '配对余弦距离': f'{1-row.correct_similarity:.6f}',
                                  '正确项相似度': f'{row.correct_similarity:.6f}',
                                  'Top1检查ID': int(row.top1_id),
                                  'Top1相似度': f'{row.top1_score:.6f}'})
            self.table('case_' + hypothesis, case_rows)
            with Image.open(image_path) as source:
                source.load()
                image = source.copy()
            fig, axes = plt.subplots(1, 2, figsize=(10, 5))
            axes[0].imshow(image, cmap='gray')
            axes[0].axis('off')
            axes[0].set_title(f'{hypothesis}：检查 {query}')
            axes[1].bar(range(len(case_rows)), [r['正确项排名'] for r in case_rows], color='#4477aa')
            for i, row in enumerate(case_rows):
                axes[1].text(i, row['正确项排名'], str(row['正确项排名']), ha='center', va='bottom')
            axes[1].set(xticks=range(len(case_rows)), xticklabels=[r['设置'] for r in case_rows],
                        ylabel='正确配对排名（越小越好）', title='固定同一查询的排名对照')
            fig.suptitle('同查询的胸片与检索排名对照')
            self.save(fig, 'case_' + hypothesis, 'val n=500固定候选；展示1个典型案例；I2T，训练种子42')
        (self.destination / 'case_evidence.json').write_text(
            json.dumps(evidence, ensure_ascii=False, indent=2), encoding='utf-8')

    def generate(self):
        self.make_tables()
        self.setup_plotting()
        self.plot_geometry()
        self.plot_spectrum()
        self.plot_private()
        self.plot_classes()
        self.plot_diseases()
        self.plot_dimension_std()
        self.plot_tsne()
        self.plot_association()
        self.plot_h3()
        self.plot_intervals()
        self.make_cases()
        audit = {'input_sha256': self.hashes, 'val_studies': len(self.val), 'test_studies': len(self.test),
                 'val_query_records': len(self.queries), 'paired_prompt_records': len(self.geo['h3_query_distance_rank']),
                 'checks': ['val/test identity separation', 'Step3 query SHA256', 'all prompt ranks/distances',
                            'Top5 correspondence', 'test summary means/SD', 'all test contrast point estimates',
                            '1000 valid bootstrap draws per supplied interval', 'geometry means', 'SVD cumulative energy',
                            'per-dimension std matches geometry summary',
                            't-SNE identity sets', 'three JPEG images decoded'],
                 'limitations': ['Test bootstrap endpoints are supplied results, not recomputed without test query ranks.']}
        (self.destination / 'report_audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')


def markdown_table(frame):
    def escape(value):
        return str(value).replace('|', '\\|').replace('\n', ' ')
    lines = ['| ' + ' | '.join(map(escape, frame.columns)) + ' |',
             '| ' + ' | '.join(['---'] * len(frame.columns)) + ' |']
    lines.extend('| ' + ' | '.join(map(escape, row)) + ' |' for row in frame.itertuples(index=False, name=None))
    return '\n'.join(lines)


def expand_tables(text, table_dir):
    def replace(match):
        path = table_dir / (match.group(1) + '.csv')
        return markdown_table(pd.read_csv(path, keep_default_na=False))
    return re.sub(r'\{\{table:([A-Za-z0-9_]+)\}\}', replace, text)


def inline(paragraph, text):
    # The report uses only bold and ordinary links; preserve visible link targets in Word.
    text = re.sub(r'\[([^]]+)\]\(([^)]+)\)', r'\1（\2）', text)
    for i, chunk in enumerate(text.split('**')):
        run = paragraph.add_run(chunk.replace('`', ''))
        run.bold = bool(i % 2)


def render_docx(markdown, destination):
    from docx import Document
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Inches, Pt

    document = Document()
    section = document.sections[0]
    section.top_margin = section.bottom_margin = Inches(.7)
    section.left_margin = section.right_margin = Inches(.65)
    for style_name in ['Normal', 'Title', 'Heading 1', 'Heading 2', 'Heading 3']:
        style = document.styles[style_name]
        style.font.name = 'Noto Sans CJK SC'
        style.element.get_or_add_rPr().get_or_add_rFonts().set(qn('w:eastAsia'), 'Noto Sans CJK SC')
    document.styles['Normal'].font.size = Pt(10)
    document.styles['Normal'].paragraph_format.space_after = Pt(6)
    lines = markdown.read_text(encoding='utf-8').splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        image = re.fullmatch(r'!\[([^]]*)\]\(([^)]+)\)', line)
        if image:
            path = markdown.parent / image.group(2)
            require(path.is_file(), f'Missing report image: {path}')
            document.add_picture(str(path), width=Inches(6.8))
            document.add_paragraph(image.group(1), style='Caption')
        elif line.startswith('|'):
            rows = []
            while i < len(lines) and lines[i].strip().startswith('|'):
                cells = [x.strip() for x in lines[i].strip().strip('|').split('|')]
                if not all(re.fullmatch(r':?-+:?', x) for x in cells):
                    rows.append(cells)
                i += 1
            table = document.add_table(rows=1, cols=len(rows[0]))
            table.style = 'Light Shading Accent 1'
            for cell, text in zip(table.rows[0].cells, rows[0]):
                inline(cell.paragraphs[0], text)
            repeat = OxmlElement('w:tblHeader')
            table.rows[0]._tr.get_or_add_trPr().append(repeat)
            for row in rows[1:]:
                require(len(row) == len(rows[0]), 'Malformed Markdown table')
                for cell, text in zip(table.add_row().cells, row):
                    inline(cell.paragraphs[0], text)
            for row in table.rows:
                for cell in row.cells:
                    for p in cell.paragraphs:
                        for run in p.runs:
                            run.font.size = Pt(8)
            continue
        elif line.startswith('#'):
            heading = re.match(r'^(#{1,4}) (.*)', line)
            require(heading is not None, 'Malformed heading')
            document.add_heading(heading.group(2), level=len(heading.group(1))-1)
        else:
            inline(document.add_paragraph(), line)
        i += 1
    footer = section.footer.paragraphs[0]
    footer.alignment = 1
    footer.add_run('第五组 · ')
    field = OxmlElement('w:fldSimple')
    field.set(qn('w:instr'), 'PAGE')
    footer._p.append(field)
    document.save(destination)


def render_documents(destination):
    for name in ['representation_analysis', 'hypothesis_validation']:
        template = destination / (name + '.template.md')
        text = expand_tables(template.read_text(encoding='utf-8'), destination / 'tables')
        require('{{' not in text, f'Unexpanded placeholder in {name}')
        output = destination / (name + '.md')
        output.write_text(text, encoding='utf-8')
        render_docx(output, destination / (name + '.docx'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, default=ROOT / 'outputs/Step3/report/inputs.json')
    parser.add_argument('--destination', type=Path, default=ROOT / 'outputs/Step3/report')
    parser.add_argument('--render-documents', action='store_true',
                        help='Render the two existing report templates without regenerating figures')
    args = parser.parse_args()
    if args.render_documents:
        render_documents(args.destination)
    else:
        Report(args.inputs, args.destination).generate()
    print('Group 5 report output:', args.destination)


if __name__ == '__main__':
    main()
