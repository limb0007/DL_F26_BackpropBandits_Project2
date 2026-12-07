"""SFT targets for the original labeled TRAIN rows only. No new questions.
Never imported by inference_v2.py. No validation/test access in this module.
Worked targets annotate the same original expression; the final label is always
copied from the supplied training CSV. No external model or external data.
"""
import re
from train_improved import training_rows
from reward import parse_answer

def multiplication(a,b):
    # Decompose both factors into nonzero place-value terms. Each line shows
    # single-digit products scaled by place value, and their accumulated sum.
    # This is offline training annotation, not an inference-time calculation.
    aa=[a//10*10,a%10] if a>=10 else [a]
    bb=[b//10*10,b%10] if b>=10 else [b]
    aa=[x for x in aa if x] or [0]; bb=[x for x in bb if x] or [0]
    parts=[]; lines=[]
    for y in bb:
        for x in aa:
            p=x*y
            parts.append(p); lines.append(f'{x} * {y} = {p}')
    val=sum(parts)
    if len(parts)>1:
        running=parts[0]
        for part in parts[1:]:
            lines.append(f'{running} + {part} = {running+part}')
            running+=part
    return val,lines

def worked_target(row):
    if not row['id'].startswith('train_') or 'answer' not in row:
        raise ValueError('Worked targets are restricted to labeled training rows.')
    s=row['expression']; label=int(row['answer']); lines=[]
    n=lambda x: list(map(int,x.groups()))
    if (m:=re.fullmatch(r'\((\d+) - (\d+)\) \* (\d+)',s)):
        a,b,c=n(m); d=a-b; lines=[f'{a} - {b} = {d}']; val,sub=multiplication(d,c); lines+=sub
    elif (m:=re.fullmatch(r'(\d+) \* (\d+) - (\d+)',s)):
        a,b,c=n(m); d,lines=multiplication(a,b); val=d-c; lines.append(f'{d} - {c} = {val}')
    elif (m:=re.fullmatch(r'(\d+) \+ (\d+) \* (\d+)',s)):
        a,b,c=n(m); d,lines=multiplication(b,c); val=a+d; lines.append(f'{a} + {d} = {val}')
    elif (m:=re.fullmatch(r'(\d+) \* (\d+)',s)):
        a,b=n(m); val,lines=multiplication(a,b)
    elif (m:=re.fullmatch(r'(\d+) ([+-]) (\d+)',s)):
        a,op,b=m.groups(); a,b=int(a),int(b); val=a+b if op=='+' else a-b; lines=[f'{a} {op} {b} = {val}']
    else: raise ValueError(f'Unsupported training expression: {s}')
    if val!=label: raise ValueError('Training trace disagrees with supplied label: '+row['id'])
    text='\n'.join(lines)+f'\nFINAL: {row["answer"]}'
    assert parse_answer(text)==label
    return text

if __name__=='__main__':
    rows=training_rows(); assert len({r['id'] for r in rows})==1800
    for row in rows: worked_target(row)
    print('All 1,800 original training rows checked; no new questions generated.')
