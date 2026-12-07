"""Select a single checkpoint on validation; export no new test prediction unless improved."""
import csv,json,shutil,subprocess,sys,zipfile
from pathlib import Path
from reward import parse_answer,INVALID

def run(*args):
    print('RUN:',*map(str,args),flush=True)
    subprocess.run([sys.executable,'-u',*map(str,args)],check=True)

def train(folder,*args):
    folder=Path(folder)
    if (folder/'stats.json').exists() and (folder/'adapter'/'adapter_model.safetensors').exists():
        print('Already completed',folder); return
    ckpts=sorted(folder.glob('checkpoint-*'),key=lambda x:int(x.name.split('-')[-1]))
    valid=[p for p in ckpts if (p/'optimizer.pt').exists() and (p/'trainer_state.json').exists()]
    run('train_v3.py',*args,'--output',folder,'--approved-worked-annotations',*(['--resume',valid[-1]] if valid else []))

def evaluate(name,adapter,stage,prompt='v3'):
    out=Path('predictions')/(name+'.csv')
    if not out.with_suffix('.metrics.json').exists():
        run(f'inference_{prompt}.py','--data','validation.csv','--adapter',adapter,'--output',out)
    m=json.loads(out.with_suffix('.metrics.json').read_text()); row=dict(name=name,stage=stage,prompt=prompt,adapter=str(adapter),**m)
    print(row,flush=True); return row

def best(rows):
    return max(rows,key=lambda r:(r['all'],r['hard'],r['medium']))

def export(rows,incumbent):
    Path('v3_metrics.json').write_text(json.dumps(rows,indent=2))
    challenger=best([r for r in rows if r['stage']=='grpo'])
    # Incumbent wins ties: avoid repeated public leaderboard-driven testing.
    chosen=challenger if challenger['all']>incumbent['all'] else incumbent
    Path('selected_v3.json').write_text(json.dumps(chosen,indent=2)); print('SELECTED:',chosen)
    out=Path('final_adapter'); shutil.copytree(chosen['adapter'],out,dirs_exist_ok=True)
    allowed={'adapter_config.json','adapter_model.safetensors','adapter_model.bin','README.md','tokenizer.json','tokenizer_config.json','special_tokens_map.json','vocab.json','merges.txt','chat_template.jinja','added_tokens.json'}
    for p in out.iterdir():
        if p.name not in allowed: shutil.rmtree(p) if p.is_dir() else p.unlink()
    if chosen is challenger:
        run('inference_v3.py','--data','test.csv','--adapter',out,'--output','submission_v3.csv')
        with open('sample_submission.csv') as f: sample=list(csv.DictReader(f))
        with open('submission_v3.csv') as f: pred=list(csv.DictReader(f))
        traces=[json.loads(l) for l in Path('submission_v3.jsonl').read_text().splitlines()]
        assert len(sample)==len(pred)==len(traces)==600
        assert [r['id'] for r in pred]==[r['id'] for r in sample]
        assert all(set(r)=={'id','answer'} and r['id']==t['id'] and int(r['answer'])==parse_answer(t['completion']) for r,t in zip(pred,traces))
        print('New candidate selected; invalid answers:',sum(int(r['answer'])==INVALID for r in pred))
    else:
        print('No improvement on validation. Keep the existing V2 submission; no new test inference.')
    with zipfile.ZipFile('project2_v3_results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for folder in ['final_adapter','predictions','figures']:
            for p in Path(folder).rglob('*'):
                if p.is_file(): z.write(p)
        for p in Path('runs').rglob('*'):
            if p.name in ('stats.json','history.json') and p.is_file(): z.write(p)
        for name in ['selected_v3.json','v3_metrics.json','submission_v3.csv','submission_v3.jsonl','train_v3.py','training_traces_v3.py','inference_v3.py','prompt_v3.py','pipeline_v3.py','inference_v2.py','prompt_v2.py','baseline.py','reward.py','train_improved.py','requirements.txt','V3_README.md','project2_v3_colab.ipynb']:
            if Path(name).exists() and (not name.startswith('submission_v3') or chosen is challenger): z.write(name)
    return chosen is challenger
