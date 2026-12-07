"""Exact V3 inference. One fixed prompt, one greedy completion, official parser.
No arithmetic evaluator, training annotations, reward, or answer lookup imported.
"""
import argparse,csv,json
from pathlib import Path
from baseline import load_base
from prompt_v3 import messages, parse_answer, INVALID

def predict(data,output,adapter=None,batch=8):
    import torch
    from peft import PeftModel
    model,tok,_=load_base()
    if adapter: model=PeftModel.from_pretrained(model,str(adapter),is_trainable=False)
    model.eval(); model.config.use_cache=True
    with open(data,newline='') as f: rows=list(csv.DictReader(f))
    if not rows: raise ValueError('Empty input')
    result=[]; traces=[]
    for i in range(0,len(rows),batch):
        chunk=rows[i:i+batch]
        prompts=[tok.apply_chat_template(messages(r['expression']),tokenize=False,add_generation_prompt=True) for r in chunk]
        inputs=tok(prompts,padding=True,add_special_tokens=False,return_tensors='pt').to('cuda')
        with torch.inference_mode():
            ids=model.generate(**inputs,do_sample=False,num_beams=1,num_return_sequences=1,max_new_tokens=128,pad_token_id=tok.pad_token_id,use_cache=True)
        texts=tok.batch_decode(ids[:,inputs['input_ids'].shape[1]:],skip_special_tokens=True)
        for r,text in zip(chunk,texts):
            pred=parse_answer(text); result.append({'id':r['id'],'answer':pred}); traces.append({'id':r['id'],'completion':text,'prediction':pred})
        if (i//batch)%10==0: print(f'Greedy {min(i+batch,len(rows))}/{len(rows)}',flush=True)
    output=Path(output); output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['id','answer']); w.writeheader(); w.writerows(result)
    output.with_suffix('.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in traces))
    # Labels, if present, are used only AFTER all predictions are generated.
    if 'answer' in rows[0]:
        scores={}
        for level in ['all','easy','medium','hard']:
            pairs=[(r,p) for r,p in zip(rows,result) if level=='all' or r['difficulty']==level]
            if pairs: scores[level]=sum(int(r['answer'])==p['answer'] for r,p in pairs)/len(pairs)
        scores['format_valid']=sum(x['answer']!=INVALID for x in result)/len(result)
        output.with_suffix('.metrics.json').write_text(json.dumps(scores,indent=2)); print(scores,flush=True)
    print(f'Saved {len(result)} single greedy predictions to {output}',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--data',type=Path,required=True); p.add_argument('--output',type=Path,required=True); p.add_argument('--adapter',type=Path); p.add_argument('--batch',type=int,default=8)
    a=p.parse_args(); predict(a.data,a.output,a.adapter,a.batch)
