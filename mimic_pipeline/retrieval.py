import json
import platform
import numpy as np
import pandas as pd
from .common import LABELS, Runtime, device_for, load_cache, load_config, manifest_path, output, parser, results, seed_all, sha256, write_json
from .metric import load_head, ranks, run_dir
from .prompt_ensemble import paired_prompt_effects, transform_cache


def group_masks(c, cache):
    positive=(cache['labels']==1)&(cache['mask']==1)
    groups=json.loads(output(c,'indices/frequency_groups.json').read_text(encoding='utf-8'))
    result={'all':np.ones(len(positive),dtype=bool)}
    for name,labels in groups.items():
        result[name]=positive[:,[LABELS.index(x) for x in labels]].any(1)
    result.update({name:positive[:,i] for i,name in enumerate(LABELS)})
    return result


def group_metrics(rank, masks, **coordinates):
    for group, keep in masks.items():
        r = rank[keep]
        n = len(r)
        yield {**coordinates, 'group': group, 'queries': n,
               'R@1': float((r <= 1).mean()) if n else None,
               'R@5': float((r <= 5).mean()) if n else None,
               'R@10': float((r <= 10).mean()) if n else None,
               'mAP': float((1 / r).mean()) if n else None}


def evaluate_one(c, cache, method, seed, split, prompts, device, *, hard_source='dynamic'):
    head=load_head(c,method,seed,device,hard_source=hard_source)
    runs=results(c,'evaluation',split)
    if hard_source != 'dynamic':
        runs=runs / hard_source
    destination=runs / method / (f'seed_{seed}' if seed is not None else 'frozen') / f'prompts_{prompts}'
    destination.mkdir(parents=True,exist_ok=True)
    with Runtime(device) as runtime:
        v,t=transform_cache(cache,head,device,prompts)
        scores=v@t.T
        rows=[];queries=[]
        masks=group_masks(c,cache)
        for direction,matrix in [('I2T',scores),('T2I',scores.T)]:
            rank=ranks(matrix);top=matrix.argmax(1)
            rows.extend(group_metrics(rank, masks, method=method, seed=seed, split=split,
                                      prompts=prompts, direction=direction))
            for i in range(len(rank)):
                queries.append({'direction':direction,'query_id':int(cache['study_id'][i]),'candidate_id':int(cache['study_id'][top[i]]),
                                'correct_id':int(cache['study_id'][i]),'rank':int(rank[i]),'AP':float(1/rank[i]),
                                'correct_similarity':float(matrix[i,i]),'top1_similarity':float(matrix[i,top[i]]),
                                'high_frequency':bool(masks['high_frequency'][i]),'low_frequency':bool(masks['low_frequency'][i])})
    pd.DataFrame(rows).to_csv(destination/'metrics.csv',index=False)
    query=pd.DataFrame(queries);query.to_csv(destination/'query_ranks.csv',index=False)
    np.savez_compressed(destination/'features.npz',study_id=cache['study_id'],patient_id=cache['patient_id'],image_feature=v,text_feature=t,
                        labels=cache['labels'],mask=cache['mask'],branch=np.array('shared' if method in ['C','D'] else 'base' if method=='R0' else 'ordinary'))
    pd.DataFrame({'candidate_id':cache['study_id']}).to_csv(destination/'candidate_order.csv',index=False)
    frame=pd.read_csv(manifest_path(c)).set_index('study_id')
    examples=[]
    image_queries=query.loc[query.direction.eq('I2T')]
    for kind,part in [('success',image_queries.loc[image_queries['rank'].eq(1)].head(5)),('failure',image_queries.loc[image_queries['rank'].gt(1)].head(5))]:
        for row in part.to_dict('records'):
            row.update(kind=kind,correct_report=frame.loc[row['correct_id'],'report'],top1_report=frame.loc[row['candidate_id'],'report'])
            examples.append(row)
    pd.DataFrame(examples).to_csv(destination/'cases.csv',index=False)
    write_json(destination/'runtime.json',{'method':method,'seed':seed,'split':split,'prompts':prompts,
                                          'hard_source':hard_source,**runtime.record()})
    return rows


def bootstrap_differences(c, split, methods, seeds):
    """Paired resampling of queries, never candidate libraries, matched by seed."""
    iterations=c['evaluation']['bootstrap_iterations'];rng=np.random.default_rng(c['seed']);rows=[]
    def query(method,seed,prompts):
        folder=f'seed_{seed}' if method!='R0' else 'frozen'
        return pd.read_csv(results(c,'evaluation',split,method,folder,f'prompts_{prompts}/query_ranks.csv'))
    comparisons=[('B','A'),('D','C'),('C','A'),('D','B')]
    for after,before in comparisons:
        if after not in methods or before not in methods:continue
        for seed in seeds:
            a=query(after,seed,1);b=query(before,seed,1)
            if not a[['direction','query_id']].equals(b[['direction','query_id']]):raise ValueError('Bootstrap query order differs')
            n=len(a)//2
            delta=((a['rank'].to_numpy().reshape(2,n)<=5).astype(float)-(b['rank'].to_numpy().reshape(2,n)<=5).astype(float)).mean(0)
            draw=rng.integers(0,n,size=(iterations,n));values=delta[draw].mean(1)
            lo,hi=np.quantile(values,[.025,.975])
            rows.append({'comparison':f'{after}-{before}','seed':seed,'metric':'bidirectional_R@5','delta':float(delta.mean()),
                         'lower_95':float(lo),'upper_95':float(hi),'iterations':iterations,'resampling':'paired queries; fixed candidate library'})
    return rows


def save_prompt_effects(c, cache, split, methods, seeds):
    base = results(c, 'evaluation', split)
    summary, by_seed, queries = paired_prompt_effects(
        base, cache, methods, seeds, c['evaluation']['bootstrap_iterations'], c['seed'],
    )
    summary.to_csv(base / 'prompt_effects.csv', index=False)
    by_seed.to_csv(base / 'prompt_effects_by_seed.csv', index=False)
    queries.to_csv(base / 'paired_prompt_queries.csv', index=False)


def save_prefix_diagnostics(c, cache, methods, seeds, device):
    rows = []
    masks = group_masks(c, cache)
    for method in methods:
        for seed in ([None] if method == 'R0' else seeds):
            head = load_head(c, method, seed, device)
            for variant, prefix in enumerate(c['features']['prompt_prefixes']):
                v, t = transform_cache(cache, head, device, variant=variant)
                scores = v @ t.T
                for direction, matrix in [('I2T', scores), ('T2I', scores.T)]:
                    rows.extend(group_metrics(ranks(matrix), masks, method=method, seed=seed, split='val',
                                              variant=variant, prefix=prefix, direction=direction))
    base = results(c, 'evaluation', 'val')
    base.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(rows)
    result.to_csv(base / 'prefix_diagnostics.csv', index=False)
    result.groupby(['method', 'variant', 'prefix', 'direction', 'group'])[
        ['R@1', 'R@5', 'R@10', 'mAP']
    ].agg(['mean', 'std']).to_csv(base / 'prefix_diagnostics_mean_std.csv')


def evaluate_budget(c, split, device):
    from .prompt_review import STRATEGIES

    evidence = results(c, 'group3', 'budget_evidence')
    budget = load_config(evidence / 'delivery_config.json')
    budget.update(step0_dir=str(evidence), step1_dir=str(evidence))
    cache = load_cache(budget, split)
    rows = []
    models = {}
    for seed in budget['training']['seeds']:
        for strategy in STRATEGIES:
            scores = evaluate_one(budget, cache, 'B', seed, split, 1, device, hard_source=strategy)
            rows.extend(dict(row, strategy=strategy) for row in scores)
            checkpoint = run_dir(budget, 'B', seed, hard_source=strategy) / 'model.pt'
            models[f'{seed}/{strategy}'] = sha256(checkpoint)
    base = results(budget, 'evaluation', split)
    table = pd.DataFrame(rows)
    table.to_csv(base / 'budget_retrieval.csv', index=False)
    table.groupby(['strategy', 'direction', 'group'])[['R@1','R@5','R@10','mAP']].agg(['mean','std']).to_csv(
        base / 'budget_retrieval_mean_std.csv',
    )
    write_json(base / 'runtime.json', {'split':split,'device':str(device),'prompts':1,
                                    'training_seeds':budget['training']['seeds'],
                                    'config_sha256':sha256(budget['_config_path']),
                                    'cache_sha256':sha256(output(budget, 'features', f'{split}.npz')),
                                    'train_cache_sha256':sha256(output(budget, 'features', 'train.npz')),
                                    'model_sha256':models})
    print('PASS: separate fixed-budget retrieval in', base, flush=True)


def main():
    p=parser('evaluate_retrieval: fixed-library bidirectional R@1/5/10 and mAP')
    p.add_argument('--method',choices=['ALL','R0','A','B','C','D'],default='ALL')
    p.add_argument('--seed',type=int,choices=[42,43,44])
    p.add_argument('--split',choices=['val','test'])
    p.add_argument('--prompts',choices=['1','5','both'],default='both')
    p.add_argument('--device',choices=['cuda','cpu'])
    diagnostics = p.add_mutually_exclusive_group()
    diagnostics.add_argument('--group4', action='store_true', help='Run all Step 2 retrieval settings on CPU and report top five')
    diagnostics.add_argument('--summarize-prompts', action='store_true', help='Read saved 1/5 rankings and generate paired H3 statistics')
    diagnostics.add_argument('--prefix-diagnostics', action='store_true', help='Evaluate each individual version on val only')
    diagnostics.add_argument('--budget-ablation', action='store_true', help='Evaluate the delivered fixed-budget B checkpoints separately with the original report')
    args=p.parse_args();c=load_config(args.config)
    split=args.split or c['evaluation']['split']
    if args.group4:
        if args.method != 'ALL' or args.seed is not None or args.prompts != 'both' or args.device == 'cuda':
            p.error('--group4 checks the complete experiment on CPU')
        from .group4 import generate
        seed_all(c['seed'])
        generate(c, split)
        return
    if args.prefix_diagnostics and split != 'val':
        p.error('--prefix-diagnostics is restricted to val')
    if args.budget_ablation:
        seed_all(c['seed']);device=device_for(c,args.device)
        evaluate_budget(c,split,device)
        return
    cache=load_cache(c,split)
    methods=c['methods'] if args.method=='ALL' else [args.method]
    seeds=[args.seed] if args.seed is not None else c['training']['seeds']
    if args.summarize_prompts:
        save_prompt_effects(c, cache, split, methods, seeds)
        return
    seed_all(c['seed']);device=device_for(c,args.device)
    if args.prefix_diagnostics:
        save_prefix_diagnostics(c, cache, methods, seeds, device)
        return
    prompt_counts=c['evaluation']['prompt_counts'] if args.prompts=='both' else [int(args.prompts)]
    rows=[]
    with Runtime(device) as runtime:
        for method in methods:
            for seed in ([None] if method=='R0' else seeds):
                for prompts in prompt_counts:
                    rows.extend(evaluate_one(c,cache,method,seed,split,prompts,device))
                    print(f'Evaluated {split} {method} seed={seed} prompts={prompts}',flush=True)
    result=pd.DataFrame(rows);base=results(c,'evaluation',split)
    result.to_csv(base/'metrics.csv',index=False)
    result.groupby(['method','prompts','direction','group'])[['R@1','R@5','R@10','mAP']].agg(['mean','std']).to_csv(base/'mean_std.csv')
    if 1 in prompt_counts:
        write_json(base/'paired_bootstrap.json',bootstrap_differences(c,split,methods,seeds))
    if prompt_counts == [1, 5]:
        save_prompt_effects(c, cache, split, methods, seeds)
    models = {f'{method}/seed_{seed}': sha256(run_dir(c, method, seed) / 'model.pt')
              for method in methods if method != 'R0' for seed in seeds}
    import torch
    record={'methods':methods,'training_seeds':seeds,'split':split,'prompts':prompt_counts,
            'config_sha256':sha256(c['_config_path']),
            'cache_sha256':sha256(output(c, 'features', f'{split}.npz')),
            'train_cache_sha256':sha256(output(c, 'features', 'train.npz')),
            'versions':{'python':platform.python_version(),'torch':str(torch.__version__),
                        'numpy':np.__version__,'pandas':pd.__version__},
            'model_sha256':models,**runtime.record()}
    write_json(base/'runtime.json',record)
    print('PASS: retrieval results in',base,flush=True)
