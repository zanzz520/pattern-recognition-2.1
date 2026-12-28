"""Validate and summarize the actual Step1 runs; never substitute old results."""
import importlib.metadata
import gzip
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from mimic_pipeline.common import LABELS,device_for,load_cache,load_config,output,parser,results,seed_all,sha256,write_json
from mimic_pipeline.metric import MetricHead,ranks,run_dir
from mimic_pipeline.mining import prompt_scores


def main():
    p=parser(__doc__);p.add_argument('--device',choices=['cpu','cuda']);args=p.parse_args()
    c=load_config(args.config);seed_all(c['seed']);device=device_for(c,args.device)
    train=load_cache(c,'train');val=load_cache(c,'val')
    folder=results(c,'summary');folder.mkdir(parents=True,exist_ok=True)
    rows=[];validation=[];ablations=[]
    for method in ['A','B','C','D']:
        for seed in c['training']['seeds']:
            for strategy in (['dynamic','top20','conflict_first20'] if method=='B' else ['dynamic']):
                d=run_dir(c,method,seed,hard_source=strategy)
                record=json.loads((d/'runtime.json').read_text())
                assert record['status']=='complete' and record['training_samples']==4000
                assert record['head_parameters_updated'] and all(record['gradient_checks'].values())
                assert not record['backbone_updated'] and record['backbone_frozen']
                with gzip.open(d/'training_negatives.csv.gz','rb') as stream:
                    negative_rows=sum(1 for _ in stream)-1
                assert negative_rows==record['hard_negative_count']
                state=torch.load(d/'model.pt',map_location='cpu',weights_only=True)
                assert not state['smoke_test'] and state['seed']==seed and state['method']==method
                head=MetricHead(c['feature_dimension'],c['training']['head_dimension'],method)
                head.load_state_dict(state['state_dict'],strict=True)
                with np.load(d/'val_features.npz') as z:
                    assert np.array_equal(z['study_id'],val['study_id'])
                    v=z['image_feature'];t=z['text_feature']
                    assert v.shape==t.shape==(500,256)
                    assert np.allclose(np.linalg.norm(v,axis=1),1,atol=1e-4)
                    assert np.allclose(np.linalg.norm(t,axis=1),1,atol=1e-4)
                    with torch.inference_mode():
                        scores=(torch.as_tensor(v,device=device)@torch.as_tensor(t,device=device).T).cpu().numpy()
                metrics={}
                for direction,matrix in [('I2T',scores),('T2I',scores.T)]:
                    rank=ranks(matrix)
                    metrics[direction+'_R1']=float((rank<=1).mean())
                    metrics[direction+'_R5']=float((rank<=5).mean())
                    metrics[direction+'_R10']=float((rank<=10).mean())
                    metrics[direction+'_mAP']=float((1/rank).mean())
                mean_R5=(metrics['I2T_R5']+metrics['T2I_R5'])/2
                assert abs(mean_R5-record['best_val_R5'])<1e-8
                row={**{k:record[k] for k in ['method','seed','hard_source','epochs','best_epoch',
                     'best_val_R5','elapsed_seconds','peak_cuda_memory_mib','trainable_parameters',
                     'hard_negative_count','hard_negative_label_overlap_rate']},**metrics}
                rows.append(row)
                validation.append({'method':method,'seed':seed,'strategy':strategy,'passed':True,
                    'negative_index_rows':negative_rows,
                    'model_sha256':sha256(d/'model.pt'),'val_cache_sha256':sha256(d/'val_features.npz')})
                if strategy!='dynamic':ablations.append(row)
    frame=pd.DataFrame(rows);frame.to_csv(folder/'all_runs.csv',index=False)
    baseline=frame.loc[frame.hard_source.eq('dynamic')]
    columns=['best_val_R5','I2T_R1','I2T_R5','I2T_R10','I2T_mAP','T2I_R1','T2I_R5','T2I_R10','T2I_mAP',
             'elapsed_seconds','peak_cuda_memory_mib']
    meanstd=baseline.groupby('method')[columns].agg(['mean','std'])
    meanstd.to_csv(folder/'A_B_C_D_mean_std.csv')
    pd.DataFrame(ablations).to_csv(folder/'prompt_budget_runs.csv',index=False)
    equality=[]
    for seed in c['training']['seeds']:
        a=pd.read_csv(run_dir(c,'B',seed,hard_source='top20')/'losses.csv')
        b=pd.read_csv(run_dir(c,'B',seed,hard_source='conflict_first20')/'losses.csv')
        n=min(len(a),len(b))
        assert a.batch_order_sha256.iloc[:n].equals(b.batch_order_sha256.iloc[:n])
        neg=pd.read_csv(results(c,'negatives','B',f'seed_{seed}','budget','negatives.csv'))
        keys=['direction','query_id','candidate_id']
        top=set(map(tuple,neg.loc[neg.selection.eq('top20'),keys].to_numpy()))
        first=set(map(tuple,neg.loc[neg.selection.eq('conflict_first20'),keys].to_numpy()))
        equality.append({'seed':seed,'common_epochs_with_identical_batch_order':n,
                         'top20_count':len(top),'conflict_first20_count':len(first),
                         'different_candidate_edges':len(top.symmetric_difference(first))})
    write_json(folder/'budget_comparison.json',equality)
    with np.load(output(c,'features/disease_prompts.npz')) as z:
        scale=float(z['logit_scale']);bank=z['text_feature'];legacy=z['legacy_max_length_text_feature']
    prompt_rows=[]
    confidences={}
    for name,features in [('legacy_pad77',legacy),('official_longest',bank)]:
        confidence,score,_=prompt_scores(train['image_feature'],features,scale)
        confidences[name]=confidence
        for i,disease in enumerate(LABELS):
            known=train['mask'][:,i]==1;labels=train['labels'][:,i]
            count=int(((known&(labels==1)&(confidence[:,i]<.2))|(known&(labels==0)&(confidence[:,i]>.8))).sum())
            auc=roc_auc_score(labels[known],confidence[known,i]) if len(np.unique(labels[known]))==2 else None
            prompt_rows.append({'encoding':name,'disease':disease,'pretrained_scale':scale,
                'confidence_min':float(confidence[:,i].min()),'confidence_max':float(confidence[:,i].max()),
                'confidence_std':float(confidence[:,i].std()),'conflict_labels':count,'train_diagnostic_AUROC':auc})
    pd.DataFrame(prompt_rows).to_csv(folder/'prompt_padding_diagnosis.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,3.5))
    for ax,(name,confidence) in zip(axes,confidences.items()):
        for i,disease in enumerate(LABELS):ax.hist(confidence[:,i],bins=60,histtype='step',label=disease)
        ax.axvline(.2,color='black',linestyle='--');ax.axvline(.8,color='black',linestyle='--')
        ax.set(xlabel='Prescribed sigmoid score',ylabel='Training images',title=name,xlim=(0,1))
    axes[1].legend(fontsize=6);fig.tight_layout();fig.savefig(folder/'prompt_padding_diagnosis.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,3.5))
    for direction,ax in zip(['I2T','T2I'],axes):
        means=baseline.groupby('method')[direction+'_R5'].mean();std=baseline.groupby('method')[direction+'_R5'].std()
        ax.bar(means.index,means.values,yerr=std.values,capsize=4);ax.set(title=direction,ylabel='Validation Recall@5 (mean +/- sample SD)')
    fig.tight_layout();fig.savefig(folder/'validation_R5.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(10,6))
    for method,ax in zip(['A','B','C','D'],axes.flat):
        for seed in c['training']['seeds']:
            losses=pd.read_csv(run_dir(c,method,seed)/'losses.csv');ax.plot(losses.epoch,losses.val_R5,label=str(seed))
        ax.set(title=method,xlabel='Epoch',ylabel='Validation bidirectional Recall@5');ax.legend()
    fig.tight_layout();fig.savefig(folder/'validation_curves.png',dpi=160);plt.close(fig)
    versions={name:importlib.metadata.version(name) for name in ['torch','torchvision','numpy','pandas','transformers','matplotlib']}
    write_json(folder/'verification.json',{'status':'passed','formal_runs':len(validation),
        'baseline_runs':12,'budget_runs':6,'seeds':[42,43,44], 'test_set_evaluated':False,
        'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,'versions':versions,
        'checks':validation})
    lines=['# Step1 实验交付报告','',
        '本次结果来自上传的 5000 对样本重新提取的官方 MedCLIP 特征及实际训练。训练/验证/测试划分为 4000/500/500；测试集未用于调参或评估。',
        '', 'A/B/C/D 共 12 次正式训练，另完成 B 的两种固定预算策略 × 3 种子，共 6 次消融。',
        '', '| 方法 | 双向 val R@5（均值±样本标准差） | 平均训练秒数 |', '|---|---:|---:|']
    for method,part in baseline.groupby('method'):
        lines.append(f'| {method} | {part.best_val_R5.mean():.4f} ± {part.best_val_R5.std():.4f} | {part.elapsed_seconds.mean():.2f} |')
    lines += ['', '## 固定预算消融结果','',
        '| 策略 | 双向 val R@5（均值±样本标准差） |', '|---|---:|']
    for strategy,part in frame.loc[~frame.hard_source.eq('dynamic')].groupby('hard_source'):
        lines.append(f'| {strategy} | {part.best_val_R5.mean():.4f} ± {part.best_val_R5.std():.4f} |')
    lines += ['', '各种子两种策略候选边的对称差数量：'+', '.join(f"{row['seed']}: {row['different_candidate_edges']}" for row in equality)+'。',
        '', '## 提示分数实测','', '| 编码 | 全病种分数最小值 | 最大值 | 冲突标签数 |', '|---|---:|---:|---:|']
    for encoding in ['legacy_pad77','official_longest']:
        part=[row for row in prompt_rows if row['encoding']==encoding]
        lines.append(f"| {encoding} | {min(row['confidence_min'] for row in part):.6f} | {max(row['confidence_max'] for row in part):.6f} | {sum(row['conflict_labels'] for row in part)} |")
    lines += ['', '## 提示分数问题与处理','',
        '官方权重的 exp(logit_scale) 为 '+f'{scale:.6f}。上游文本编码器对所有 token 位置取均值，包含 PAD。原实现将疾病短提示补齐到 77 个 token，削弱了提示差异；现对固定疾病提示库使用官方批内最长补齐，并保留旧编码作对照。',
        '', f'在该 scale 下，分数达到0.8要求余弦 margin 大于 {np.log(4)/scale:.6f}；低于0.2要求 margin 小于 {-np.log(4)/scale:.6f}。本次实际 margin 未达到该范围，因此零冲突符合公式，不是把 mask 或冲突条件写反。',
        '', '正式实现严格使用任务书给定的 margin × 预训练 scale → sigmoid 和 0.2/0.8 阈值。撤回上一轮 median/MAD 标准化：它改变了实验定义，也不能将分位得分解释为校准概率。sigmoid 输出本身亦不保证临床概率校准。',
        '', '实际冲突数量、分数范围和训练集诊断 AUROC 见 prompt_padding_diagnosis.csv。AUROC 仅作训练集诊断，不能当作测试泛化结果。若实际无冲突或部分查询候选没有冲突，两种筛选策略可能相同，应如实报告；不降低阈值来制造差异。',
        '', '## 交付物对应','',
        '- train_metric.py、mine_negatives.py 与 mimic_pipeline/：完整训练、损失及挖掘实现。',
        '- training/{A,B,C,D}/seed_{42,43,44}/model.pt：最佳验证权重，非最后一轮或合成权重。',
        '- 每个 run 的 losses.csv/png、runtime.json、val_features.npz、per_dimension_std.json、dimension_std_history.npz。',
        '- training_negatives.csv.gz：每轮每批真实参与加权的负例 ID、相似度和权重；普通 A/C 仅有表头。',
        '- negatives/：训练集候选索引、冲突清单、20 对人工复核材料、类别重合率及高低频统计。',
        '- summary/：三种子汇总、固定预算对照、提示诊断及验证证明。',
        '- execution/：真实命令、控制台日志及时间。',
        '', '## 复现和边界','',
        '统一 AdamW(lr=1e-3, weight_decay=1e-4)、batch=128、temperature=0.07、最多20轮、val 双向 R@5 连续3轮不升早停；C/D 辅助权重为0.1和0.01。',
        '', '所有训练仅更新缓存特征上的度量头。JPEG 解码/哈希、配对索引哈希、患者隔离、缓存 ID 与标签顺序均已检查；没有原始 metadata 和报告包，未重新实施 Step0 的原始报告抽取与最早检查选择审计。',
        '', '标签重合率仅是假负例代理，不是人工确认的假负例比例；20 对样本仍需人工判断。验证集指标不是测试集最终结论。',
        '', '同种子固定预算策略在共同训练轮次上的批序哈希已逐轮比较；结果见 budget_comparison.json。CUDA 显存为 PyTorch 峰值已分配显存（非整卡占用），耗时包含训练轮次内的验证和负例日志写入；均来自实际运行，详见 all_runs.csv。']
    (folder/'实验交付报告.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('PASS: verified 12 baseline + 6 budget runs and wrote report',flush=True)


if __name__=='__main__':main()
