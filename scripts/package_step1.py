"""Build a self-contained cached-feature Step1 delivery after verification."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import zipfile

ROOT=Path(__file__).resolve().parents[1]


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--destination',default=str(ROOT.parent/'Step1_delivery'))
    args=p.parse_args();dest=Path(args.destination).resolve()
    verification=ROOT/'outputs/local_step1/summary/verification.json'
    proof=json.loads(verification.read_text())
    assert proof['status']=='passed' and proof['formal_runs']==18
    if dest.exists():raise FileExistsError('Refusing to overwrite delivery: '+str(dest))
    dest.mkdir(parents=True)
    for name in ['mimic_pipeline','tests','scripts']:
        shutil.copytree(ROOT/name,dest/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    for name in ['train_metric.py','mine_negatives.py','extract_features.py','prepare_data.py',
                 'evaluate_retrieval.py','analyze_geometry.py','requirements-medclip.txt','requirements-lock.txt','hypotheses.md']:
        shutil.copy2(ROOT/name,dest/name)
    shutil.copytree(ROOT/'outputs/local_step0',dest/'outputs/local_step0')
    shutil.copytree(ROOT/'outputs/local_step1',dest/'outputs/local_step1')
    (dest/'configs').mkdir()
    for name in ['default.json','local.json']:
        shutil.copy2(ROOT/'configs/local.json',dest/'configs'/name)
    shutil.copy2(ROOT/'configs/default.json',dest/'configs/upstream_default.json')
    shutil.copy2(ROOT/'outputs/local_step1/summary/实验交付报告.md',dest/'实验交付报告.md')
    changes=subprocess.run(['git','-C',str(ROOT),'diff','--','mimic_pipeline','README.md'],capture_output=True,check=True).stdout
    (dest/'implementation_changes.diff').write_bytes(changes)
    (dest/'README.md').write_text('''# Step1 完整交付

实际完成：A/B/C/D × 42/43/44 共12次训练，以及固定预算 Top20 / conflict-first20 × 3种子共6次消融。
请先读根目录《实验交付报告.md》，再看 outputs/local_step1/summary/。

## 文件位置

- train_metric.py、mine_negatives.py：所需入口；实际实现位于 mimic_pipeline/，请整体保留。
- outputs/local_step1/training/{A,B,C,D}/seed_{42,43,44}/model.pt：12份正式权重。
- outputs/local_step1/training/B/seed_*_top20 与 seed_*_conflict_first20：6份固定预算消融权重。
- 每个训练目录：losses.csv/png、runtime.json、val_features.npz、逐维标准差、完整逐批训练负例 gzip CSV。
- outputs/local_step1/negatives/：负例索引、20对人工复核材料、提示冲突清单和统计。
- outputs/local_step1/execution/：测试、特征提取、训练、挖掘、汇总命令及真实日志。
- outputs/local_step0/features/ 与 indices/：完整缓存和配对顺序，可直接复现下游训练。
- artifact_manifest.json：交付文件的 SHA256 和大小；verify_delivery.py：完整性验证。

## 环境与使用

使用 Python 3.11。先安装 torch==2.5.1 和 torchvision==0.20.1（本次为 cu121），再安装 requirements-medclip.txt。

```powershell
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements-medclip.txt
python verify_delivery.py
python -m unittest discover -s tests -v
python train_metric.py --method ALL --device cuda
python mine_negatives.py --method B --mode budget --device cuda
python train_metric.py --method B --hard-source top20 --device cuda
python train_metric.py --method B --hard-source conflict_first20 --device cuda
```

训练命令默认验证并复用本交付内已经完成的同配置结果；真正重训需加 --force。CPU 可显式加 --device cpu，结果和耗时可能与 GPU 略有差异。

完整重跑下游流程（测试、smoke、12次正式训练、6次消融及汇总）：

```powershell
python scripts/run_step1.py --skip-features --config configs/default.json --device cuda
```

本压缩包是下游任务交付，包含训练所需缓存，不重复打包8.8GB图像源包、Python环境或547MB骨干权重。
仅使用缓存训练无需加载骨干；缓存元数据核验原始官方权重哈希，原工作区中还核对了骨干文件训练前后哈希未变。
如需从图片重新提取特征，原工作区保存了 data_source/subset、group_repo/MedCLIP 和 hf_cache；解压交付到其他机器时，需要另外准备这些原始资产并按 configs/default.json 设置路径。

## 实验说明

正式提示评分遵循任务书原公式和0.2/0.8阈值。上一轮 median/MAD 标准化已撤回。
新实现只修复短提示的补齐方式，并保留旧编码作为对照；不保证会出现冲突，也不把 sigmoid 输出当作已校准临床概率。
所有指标是验证集开发结果；测试集未评估。标签重合率是假负例代理，20对材料仍需人工复核。
''',encoding='utf-8')
    (dest/'verify_delivery.py').write_text('''import hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parent
items=json.loads((root/'artifact_manifest.json').read_text(encoding='utf-8'))['files']
for item in items:
    p=root/item['path'];h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    assert p.stat().st_size==item['bytes'] and h.hexdigest()==item['sha256'],item['path']
print('PASS:',len(items),'files verified')
''',encoding='utf-8')
    entries=[{'path':p.relative_to(dest).as_posix(),'bytes':p.stat().st_size,'sha256':digest(p)}
             for p in sorted(dest.rglob('*')) if p.is_file()]
    (dest/'artifact_manifest.json').write_text(json.dumps({'status':'complete','formal_runs':18,'files':entries},ensure_ascii=False,indent=2),encoding='utf-8')
    subprocess.run([__import__('sys').executable,str(dest/'verify_delivery.py')],check=True)
    archive=dest.with_suffix('.zip')
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for path in sorted(dest.rglob('*')):
            if path.is_file():z.write(path,Path(dest.name)/path.relative_to(dest))
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    print('PASS: delivery',dest,'archive',archive,'bytes',archive.stat().st_size,flush=True)


if __name__=='__main__':main()
