import json
import random

with open('/data/lvxiucheng/caochengyu/Iter/results/iter/STaR-11/HOVER_V=1_N=-1_Llama3.1-8b_iteration_test_v2_deepseek.json', 'r') as f:
    data1 = json.load(f)

with open('/data/lvxiucheng/caochengyu/Iter/results/iter/HOVER_V=1_N=-1_Llama3.1-8b_iteration_dev_vrd10.json', 'r') as f:
    data2 = json.load(f)

entry = []
for en1, en2 in zip(data1, data2):
    if en1['prediction'] != en1['gold'] and en2['prediction'] == en2['gold']:
        en1['rationale2'] = en2['rationale']
        entry.append(en1)

with open('results/compare.json', 'w') as f:
    json.dump(entry, f)

print(len(entry))
