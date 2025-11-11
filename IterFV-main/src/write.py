import json

with open('/home/caochengyu/Iter/results/iter/analyzed_T5.json', 'r') as f:
    data = json.load(f)

mp = {}
for entry in data:
    if entry['generate_text'] == 'None':
        if 'correct' not in mp:
            mp['correct'] = 1
        else:
            mp['correct'] += 1
    else:
        ls = entry['generate_text'].split('ERROR: ')[-1]
        ls = eval(ls)
        for tp in ls:
            if tp not in mp.keys():
                mp[tp] = 1
            else:
                mp[tp] += 1

ls = []
for key, val in mp.items():
    ls.append(val/len(data))
    print(key, val / len(data))
print(sum(ls))