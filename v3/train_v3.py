"""Original course base model; LoRA-only SFT followed by TRL GRPO."""
import argparse,json,time,random
from pathlib import Path
from baseline import load_base,CAP
from train_improved import training_rows,sft_collator
from prompt_v3 import messages,parse_answer,INVALID
from reward import arithmetic_reward
from training_traces_v3 import worked_target

# Qwen hidden 896, KV 128, MLP 4864, 24 layers. Actual cap is checked below.
RANKS={'broad':{'q_proj':4,'k_proj':4,'v_proj':4,'o_proj':4,'gate_proj':1,'up_proj':1,'down_proj':1},
       'qv':{'q_proj':14,'v_proj':14}}

def build_model(a):
    from peft import LoraConfig,PeftModel,get_peft_model
    model,tok,bf16=load_base()
    if a.init_adapter: model=PeftModel.from_pretrained(model,str(a.init_adapter),is_trainable=True)
    else:
        ranks=RANKS[a.layout]; r=max(ranks.values())
        model=get_peft_model(model,LoraConfig(task_type='CAUSAL_LM',r=r,lora_alpha=2*r,target_modules=list(ranks),rank_pattern=ranks,alpha_pattern={k:2*v for k,v in ranks.items()},bias='none',lora_dropout=0.0))
    for name,p in model.named_parameters():
        if p.requires_grad:
            assert 'lora_' in name, name
            p.data=p.data.float()
    count=sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert 0<count<=CAP, f'Parameter cap violation: {count}'
    print(f'Trainable parameters: {count:,}',flush=True)
    return model,tok,bf16,count

def sft_data(tok,rows,targets):
    from datasets import Dataset
    examples=[]; max_target=0
    for row in rows:
        prompt=messages(row['expression']); answer=worked_target(row) if targets=='worked' else 'FINAL: '+row['answer']
        prefix=tok.apply_chat_template(prompt,tokenize=True,add_generation_prompt=True)
        whole=tok.apply_chat_template(prompt+[{'role':'assistant','content':answer}],tokenize=True,add_generation_prompt=False)
        assert whole[:len(prefix)]==prefix
        max_target=max(max_target,len(whole)-len(prefix))
        assert len(whole)-len(prefix)<=128, f'Target too long: {row["id"]}'
        examples.append({'input_ids':whole,'attention_mask':[1]*len(whole),'labels':[-100]*len(prefix)+whole[len(prefix):]})
    print('Maximum target tokens:',max_target,flush=True)
    return Dataset.from_list(examples)

def dense_reward(completions,answer,**kwargs):
    # Only supplied training labels. Correctness dominates all partial credit.
    result=[]
    for c,a in zip(completions,answer):
        t=c[0]['content'] if isinstance(c,list) else c
        p=parse_answer(t); a=int(a)
        if p==a: result.append(1.0)
        elif p==INVALID: result.append(0.0)
        else: result.append(0.10+0.15/(1+abs(p-a)/max(1,abs(a))))
    return result

def grpo_data(rows,seed):
    from datasets import Dataset
    # Fixed train-only weighting, not based on validation/test or row IDs at inference.
    weighted=[r for r in rows for _ in range(8 if r['difficulty']=='hard' and not r['expression'].startswith('(') else 3 if r['difficulty']=='hard' else 1)]
    random.Random(seed).shuffle(weighted)
    return Dataset.from_list([{'prompt':messages(r['expression']),'answer':int(r['answer'])} for r in weighted])

def train(a):
    import torch
    from transformers import Trainer,TrainingArguments,set_seed
    from trl import GRPOConfig,GRPOTrainer
    rows=training_rows(); set_seed(a.seed)
    model,tok,bf16,n=build_model(a); a.output.mkdir(parents=True,exist_ok=True)
    common=dict(output_dir=str(a.output),learning_rate=a.lr,fp16=not bf16,bf16=bf16,gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False},logging_steps=10,report_to='none',seed=a.seed,data_seed=a.seed,remove_unused_columns=False,optim='adamw_torch',max_grad_norm=1.,warmup_ratio=.05,lr_scheduler_type='cosine')
    if a.mode=='sft':
        model.config.use_cache=False
        cfg=TrainingArguments(**common,num_train_epochs=a.epochs,max_steps=a.steps or -1,per_device_train_batch_size=4,gradient_accumulation_steps=4,save_strategy='epoch',save_total_limit=None)
        trainer=Trainer(model=model,args=cfg,train_dataset=sft_data(tok,[r for r in rows for _ in range(3 if r['difficulty']=='hard' and not r['expression'].startswith('(') else 1)],a.targets),data_collator=sft_collator(tok),processing_class=tok)
    else:
        assert a.init_adapter and a.steps>0
        common.update(warmup_ratio=0.,warmup_steps=20,lr_scheduler_type='constant_with_warmup')
        cfg=GRPOConfig(**common,max_steps=a.steps,per_device_train_batch_size=4,gradient_accumulation_steps=4,num_generations=8,max_prompt_length=192,max_completion_length=128,temperature=a.temperature,top_p=1.,top_k=None,beta=a.beta,loss_type='grpo',num_iterations=1,use_vllm=False,save_strategy='steps',save_steps=a.save_every,save_only_model=False)
        trainer=GRPOTrainer(model=model,args=cfg,processing_class=tok,reward_funcs=arithmetic_reward if a.reward=='exact' else dense_reward,train_dataset=grpo_data(rows,a.seed))
    start=time.monotonic(); torch.cuda.reset_peak_memory_stats()
    trainer.train(resume_from_checkpoint=str(a.resume) if a.resume else None)
    trainer.save_model(str(a.output/'adapter')); tok.save_pretrained(str(a.output/'adapter'))
    stats={'trainable_parameters':n,'seconds':time.monotonic()-start,'gpu':torch.cuda.get_device_name(),'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,'optimizer_steps':trainer.state.global_step,'config':{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}}
    (a.output/'history.json').write_text(json.dumps(trainer.state.log_history,indent=2)); (a.output/'stats.json').write_text(json.dumps(stats,indent=2)); print(stats,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('mode',choices=['sft','grpo']); p.add_argument('--output',type=Path,required=True); p.add_argument('--init-adapter',type=Path); p.add_argument('--resume',type=Path); p.add_argument('--layout',choices=RANKS,default='broad'); p.add_argument('--targets',choices=['worked','labels'],default='worked'); p.add_argument('--epochs',type=int,default=12); p.add_argument('--steps',type=int,default=0); p.add_argument('--lr',type=float); p.add_argument('--seed',type=int,default=42); p.add_argument('--save-every',type=int,default=150); p.add_argument('--reward',choices=['exact','dense'],default='dense'); p.add_argument('--temperature',type=float,default=.8); p.add_argument('--beta',type=float,default=.02)
    p.add_argument('--approved-worked-annotations',action='store_true',help='Set only if instructor permits worked annotations on supplied training rows'); a=p.parse_args();
    if not a.approved_worked_annotations: p.error('V3 continues V2, which used derived worked annotations. Confirm instructor permission before running.');
    a.lr=a.lr or (2e-4 if a.mode=='sft' else 1e-5); train(a)
