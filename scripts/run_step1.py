"""Run the complete Step1 experiment on the supplied prepared subset."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--config',default='configs/local.json')
    p.add_argument('--device',default='cuda',choices=['cuda','cpu'])
    p.add_argument('--skip-features',action='store_true')
    args=p.parse_args()
    config=(ROOT/args.config).resolve()
    c=json.loads(config.read_text(encoding='utf-8'))
    log_root=ROOT/c['step1_dir']/'execution'
    log_root.mkdir(parents=True,exist_ok=True)
    env=os.environ.copy()
    env['HF_HOME']=str(ROOT.parent/'hf_cache')
    env['HF_HUB_DISABLE_TELEMETRY']='1'
    env['PYTHONIOENCODING']='utf-8'
    commands=[['-m','unittest','discover','-s','tests','-v']]
    def task(script,*extra):
        return [script,'--config',str(config),'--device',args.device,*extra]
    if not args.skip_features:
        commands += [task('scripts/check_medclip.py','--offline'),task('extract_features.py')]
    commands += [task('train_metric.py','--smoke-test'),task('train_metric.py')]
    commands += [task('mine_negatives.py','--method',method) for method in ['B','D']]
    commands += [task('mine_negatives.py','--method','B','--mode','budget')]
    commands += [task('train_metric.py','--method','B','--hard-source',strategy)
                 for strategy in ['top20','conflict_first20']]
    commands += [task('evaluate_retrieval.py','--split','val','--prompts','1')]
    commands += [task('scripts/summarize_step1.py')]
    records=[]
    for i,command in enumerate(commands):
        started=datetime.now(timezone.utc).isoformat()
        log=log_root/f'{i:02d}_{Path(command[0]).stem}.log'
        print('RUN',sys.executable,*command,flush=True)
        with log.open('w',encoding='utf-8') as stream:
            proc=subprocess.Popen([sys.executable,*command],cwd=ROOT,env=env,
                stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding='utf-8',errors='replace')
            for line in proc.stdout:
                stream.write(line);stream.flush();print(line,end='',flush=True)
            code=proc.wait()
        records.append({'command':[sys.executable,*command],'started_utc':started,
                        'finished_utc':datetime.now(timezone.utc).isoformat(),
                        'exit_code':code,'log':str(log.relative_to(ROOT))})
        (log_root/'commands.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
        if code:
            raise SystemExit(code)
    print('PASS: all Step1 phases complete',flush=True)


if __name__=='__main__':main()
