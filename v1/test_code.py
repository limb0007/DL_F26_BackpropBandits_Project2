"""CPU-only checks; actual training is verified by the notebook's GPU smoke tests."""
from collections import Counter
from reward import parse_answer, arithmetic_reward, INVALID
from train_improved import training_rows, shaped_reward
from select_model import read

rows = training_rows()
assert Counter(r['difficulty'] for r in rows) == {'easy':600,'medium':600,'hard':600}
assert len(read('validation.csv')) == 300
assert len(read('test.csv')) == 600
assert 'answer' not in read('test.csv')[0]
assert [r['id'] for r in read('test.csv')] == [r['id'] for r in read('sample_submission.csv')]
assert 540672 // 8 * 14 == 946176 < 1000000
assert parse_answer('working\nFINAL: -12') == -12
assert parse_answer('FINAL: 1\nFINAL: 2') == INVALID
assert parse_answer('') == INVALID
assert arithmetic_reward(['FINAL: 7','FINAL: 8','7'],[7,7,7]) == [1.0,0.1,0.0]
r = shaped_reward(['FINAL: 7','FINAL: 8','FINAL: 100','7'],[7]*4)
assert r[0] == 1 and 0.1 < r[2] < r[1] < 0.2 and r[3] == 0
assert shaped_reward([[{'role':'assistant','content':'FINAL: 0'}]],[0]) == [1.0]
print('CPU checks passed: data integrity, parser, reward, cap arithmetic, submission IDs.')
