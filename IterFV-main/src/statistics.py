import json
import re

with open('results/iter/tmp.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

dicts = {}
for entry in data:
    generated_text = entry['generate_text']
    res = generated_text.split('ERROR: ')[-1]
    if res not in dicts.keys():
        dicts[res] = 0
    else:
        dicts[res] += 1

for key, value in dicts.items():
    print(f'{key}: {value}')
