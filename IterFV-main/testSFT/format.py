import json
import random

with open('./data/HOVER_V=1_N=4000_deepseek_iteration_train_vg10.json', 'r') as f:
    data = json.load(f)

instruction = f'''You are a decision-making agent verifying a given claim. 
You should collect the data to verify a given claim: 
Query: Useful for when you need to collect the information to anaphora resolution. Query cannot contain pronouns.
Verify: Useful to verify the part of the claim. The sub-claim to be verify must be one-hop.
End: The verification process can only be ended when Transfer is True or False or common sense
Transfer {{i}}: Use the Observation information to simplify the claim.'''

res = []
for entry in data:
    if entry['gold'] != entry['prediction']:
        continue
    entry_list = entry['rationale'].split('\n')
    tmp = ""
    for en in entry_list:
        en = en.strip()
        if en.startswith('Claim:'):
            tmp += en.strip()
        elif en.startswith('Action'):
            ins, ous = en.split(': ', 1)
            res.append({
                'instruction': instruction,
                'input': f"{tmp}\n{ins}: ",
                'output': f"{ous}",
            })
            tmp += '\n' + en.strip()
        elif en.startswith('Observation'):
            tmp += '\n' + en.strip()
        elif en.startswith('Transfer'):
            ins, ous = en.split(': ', 1)
            res.append({
                'instruction': instruction,
                'input': f"{tmp}\n{ins}: ",
                'output': f"{ous}",
            })
            tmp += '\n' + en.strip()

random.shuffle(res)

with open('data/diy3.json', 'w', encoding='utf-8') as f:
    json.dump(res, f, ensure_ascii=False, indent=4)
