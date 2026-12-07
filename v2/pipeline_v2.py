"""Run stages, select using validation only, and export reproducible artifacts."""
import csv,json,shutil,subprocess,sys,zipfile
from pathlib import Path

def run(*args):
    args=list(map(str,args)); print('RUN:',*args,flush=True)
    subprocess.run([sys.executable,'-u',*args],check=True)

def train_stage(folder,*args):
    folder=Path(folder)
    if (folder/'stats.json').exists() and (folder/'adapter'/'adapter_model.safetensors').exists():
        print('Already finished:',folder); return
    ckpts=sorted(folder.glob('checkpoint-*'),key=lambda x:int(x.name.split('-')[-1]))
    resume=['--resume',ckpts[-1]] if ckpts and (ckpts[-1]/'trainer_state.json').exists() and (ckpts[-1]/'optimizer.pt').exists() else []
    run('train_v2.py',*args,'--output',folder,*resume)

def evaluate(name,adapter=None,stage='sft'):
    out=Path('predictions')/(name+'.csv'); metric=out.with_suffix('.metrics.json')
    if not (out.exists() and metric.exists()):
        run('inference_v2.py','--data','validation.csv','--output',out,*(['--adapter',adapter] if adapter else []))
    row=dict(name=name,adapter=str(adapter) if adapter else None,stage=stage,**json.loads(metric.read_text()))
    print(name, f'{row["all"]:.2%}', {k:round(row[k]*100,2) for k in ('easy','medium','hard')}); return row

def sft_candidates(folder,layout,epochs):
    result=[]; folder=Path(folder)
    for p in sorted(folder.glob('checkpoint-*'),key=lambda x:int(x.name.split('-')[-1])):
        state=json.loads((p/'trainer_state.json').read_text()); ep=round(state.get('epoch',0))
        if ep in {3,6,9,12,15,18,21,24} and ep<epochs:
            result.append(evaluate(f'sft_{layout}_e{ep}',p,'sft'))
    result.append(evaluate(f'sft_{layout}_final',folder/'adapter','sft')); return result

def grpo_candidates(folder,kind):
    folder=Path(folder); result=[]
    for p in sorted(folder.glob('checkpoint-*'),key=lambda x:int(x.name.split('-')[-1])):
        result.append(evaluate(f'grpo_{kind}_{p.name}',p,'grpo'))
    if not result: result.append(evaluate(f'grpo_{kind}_final',folder/'adapter','grpo'))
    return result

def best(rows):
    # Fixed tie break: highest overall exact accuracy, then hard, then medium.
    return max(rows,key=lambda r:(r['all'],r['hard'],r['medium']))

def save_rows(rows):
    Path('v2_metrics.json').write_text(json.dumps(rows,indent=2))

def export(rows,chosen):
    # The test dataset is opened only after a single GRPO checkpoint is fixed.
    Path('selected_v2.json').write_text(json.dumps(chosen,indent=2))
    out=Path('final_adapter'); shutil.copytree(chosen['adapter'],out,dirs_exist_ok=True)
    # Keep only adapter and tokenizer files, not optimizer/training state.
    for f in out.iterdir():
        if f.name not in {'adapter_config.json','adapter_model.safetensors','adapter_model.bin','README.md','tokenizer.json','tokenizer_config.json','special_tokens_map.json','vocab.json','merges.txt','chat_template.jinja','added_tokens.json'}:
            shutil.rmtree(f) if f.is_dir() else f.unlink()
    run('inference_v2.py','--data','test.csv','--adapter',out,'--output','submission_v2.csv')
    with open('sample_submission.csv') as f: sample=list(csv.DictReader(f))
    with open('submission_v2.csv') as f: pred=list(csv.DictReader(f))
    assert len(pred)==len(sample)==600 and [x['id'] for x in pred]==[x['id'] for x in sample]
    assert all(set(x)=={'id','answer'} for x in pred)
    traces=[json.loads(l) for l in Path('submission_v2.jsonl').read_text().splitlines()]
    from reward import parse_answer,INVALID
    assert len(traces)==600 and all(x['id']==t['id'] and int(x['answer'])==parse_answer(t['completion']) for x,t in zip(pred,traces))
    print('Invalid model completions:',sum(int(x['answer'])==INVALID for x in pred))
    save_rows(rows)
    with zipfile.ZipFile('project2_v2_results.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
        for folder in ['final_adapter','predictions','figures']:
            for p in Path(folder).rglob('*'):
                if p.is_file(): z.write(p)
        for p in Path('runs').rglob('*'):
            if p.is_file() and p.name in ['stats.json','history.json']: z.write(p)
        for name in ['submission_v2.csv','submission_v2.jsonl','selected_v2.json','v2_metrics.json','v1_metrics.json','train_v2.py','training_traces.py','inference_v2.py','prompt_v2.py','pipeline_v2.py','train_improved.py','baseline.py','reward.py','requirements.txt','V2_README.md','project2_v2_colab.ipynb']:
            if Path(name).exists(): z.write(name)
    print('Exported project2_v2_results.zip')
