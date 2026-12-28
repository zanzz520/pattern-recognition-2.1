"""Frozen MedCLIP disease-prompt scoring for the training split."""
import warnings

import numpy as np
import pandas as pd

from .common import LABELS, output, write_json


def prompt_scores(images, prompts, scale):
    """Assignment formula, without fitted rescaling or label-based calibration."""
    images=np.asarray(images);prompts=np.asarray(prompts)
    if images.ndim!=2 or prompts.shape!=(len(LABELS),3,images.shape[1]):
        raise ValueError('Expected image [N,d] and disease prompt [5,3,d] features')
    if not np.isfinite(images).all() or not np.isfinite(prompts).all() or not np.isfinite(scale) or scale<=0:
        raise ValueError('Nonfinite features or invalid pretrained logit scale')
    for x in [images,prompts]:
        if not np.allclose(np.linalg.norm(x,axis=-1),1,atol=1e-4):
            raise ValueError('Prompt similarities require unit features')
    similarities=np.einsum('nd,kpd->nkp',images,prompts)
    score=((similarities[:,:,0]+similarities[:,:,1])/2-similarities[:,:,2])*scale
    confidence=1/(1+np.exp(-np.clip(score,-80,80)))
    return confidence,score,similarities


def conflict_flags(c, cache, details=False, *, prompt_path=None):
    with np.load(prompt_path or output(c,'features/disease_prompts.npz')) as z:
        prompts=z['text_feature'];scale=float(z['logit_scale'])
        if z['prompts'].tolist()!=c['mining']['disease_prompts']:
            raise ValueError('Cached disease prompts differ from the configuration')
        if 'label_names' in z and z['label_names'].tolist()!=LABELS:
            raise ValueError('Disease prompt label order differs from cache labels')
    confidence,score,similarities=prompt_scores(cache['image_feature'],prompts,scale)
    conflict=((cache['labels']==1)&(confidence<c['mining']['conflict_positive_threshold']) |
              (cache['labels']==0)&(confidence>c['mining']['conflict_negative_threshold'])) & (cache['mask']==1)
    flags=conflict.any(1)
    if not flags.any():
        warnings.warn('No prompt conflicts at the prescribed 0.2/0.8 thresholds; budget strategies may coincide. See prompt_diagnostics.json.')
    return (flags,confidence,score,similarities) if details else (flags,confidence)


def write_conflicts(c, cache, details, directory):
    conflict, confidence, raw_score, prompt_similarities = details
    directory.mkdir(parents=True, exist_ok=True)
    conflict_frame={'study_id':cache['study_id'],'conflict':conflict}
    for i,name in enumerate(LABELS):
        valid=cache['mask'][:,i]==1
        label=cache['labels'][:,i]
        conflict_frame[f'{name}_label']=np.where(valid,label,np.nan)
        conflict_frame[f'{name}_valid']=valid
        conflict_frame[f'{name}_conflict']=valid & (
            ((label==1)&(confidence[:,i]<c['mining']['conflict_positive_threshold'])) |
            ((label==0)&(confidence[:,i]>c['mining']['conflict_negative_threshold']))
        )
        conflict_frame[name]=confidence[:,i]
        conflict_frame[f'{name}_raw_score']=raw_score[:,i]
        for j,kind in enumerate(['disease','anatomy','negation']):
            conflict_frame[f'{name}_{kind}_similarity']=prompt_similarities[:,i,j]
    pd.DataFrame(conflict_frame).to_csv(directory/'conflicts.csv',index=False)
    diagnostics={'formula':'sigmoid(cached_pretrained_scale * (mean(disease,anatomy)-negation))',
                 'source_split':'train', 'calibration':'none', 'conflict_samples':int(conflict.sum()), 'diseases':{}}
    for i,name in enumerate(LABELS):
        known=cache['mask'][:,i]==1
        diagnostics['diseases'][name]={'confidence_min':float(confidence[:,i].min()),
            'confidence_max':float(confidence[:,i].max()),'confidence_mean':float(confidence[:,i].mean()),
            'confidence_std':float(confidence[:,i].std()),'known_labels':int(known.sum()),
            'positive_conflicts':int((known&(cache['labels'][:,i]==1)&(confidence[:,i]<c['mining']['conflict_positive_threshold'])).sum()),
            'negative_conflicts':int((known&(cache['labels'][:,i]==0)&(confidence[:,i]>c['mining']['conflict_negative_threshold'])).sum())}
    write_json(directory/'prompt_diagnostics.json',diagnostics)
    return diagnostics
