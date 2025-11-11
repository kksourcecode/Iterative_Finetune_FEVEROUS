import argparse
import json
import random

from openai import OpenAI
from tqdm import tqdm


def generate(client, text):
    response = client.chat.completions.create(
        model=args.model,
        messages=[
            {"role": "user", "content": f"{text}"},
        ],
        stream=False,
        timeout=180
    )
    print(response.choices[0].message.content)
    return response.choices[0].message.content


def construct(client, claim, label, evidence):
    prompts = f'''The following is the rationale of fact-checking through iterative question-answering. In each round, the agent takes an action (query or verify), the observation returns the query and verify results, and the transfer part verifies or resolves the claim based on the information in the observation. 
Now you need to generate the above rationale based on the claim, evidence, and label.
# Key Explain
Verify: Useful to verify the part of the claim. The sub-claim to be verify must be one-hop.
End: The verification process can only be ended when Transfer is True or False or common sense.
Observation: the result of the verify action. only return 'True.' or 'False.'
Transfer {{i}}: Use the Observation {{i}} information to remove the verified part of the Transfer {{i - 1}}.

# Correct Rationale 1
Rationale:
Claim: [In 1959, former Chilean boxer Alfredo Cornejo Cuevas (born June 6, 1933) won the gold medal in the welterweight division at the Pan American Games (held in Chicago, United States, from August 27 to September 7) in Chicago, United States, and the world amateur welterweight title in Mexico City.]
Action 1: Verify[Alfredo Cornejo Cuevas was born in June 6, 1933.]
Observation 1: [True.]
Transfer 1: [In 1959, former Chilean boxer Alfredo Cornejo Cuevas won the gold medal in the welterweight division at the Pan American Games (held in Chicago, United States, from August 27 to September 7) in Chicago, United States, and the world amateur welterweight title in Mexico City.]
Action 2: Verify[Alfredo Cornejo Cuevas won the gold medal in the welterweight division at the Pan American Games in 1959.]
Observation 2: [True.]
Transfer 2: [The Pan American Games in 1959 was held in Chicago, United States, from August 27 to September 7. Alfredo Cornejo Cuevas won the world amateur welterweight title in Mexico City.]
Action 3: Verify[The Pan American Games in 1959 was held in Chicago, United States, from August 27 to September 7.]
Observation 3: [True.]
Transfer 3: [Alfredo Cornejo Cuevas won the world amateur welterweight title in Mexico City.]
Action 4: Verify[Alfredo Cornejo Cuevas won the world amateur welterweight title in Mexico City.]
Transfer 4: [True.]
Action 5: End[supports]

# Correct Rationale 2
Rationale:
Claim: [The Footwork FA12, which was intended to start the season, finally debuted at the San Marino Grand Prix, a Formula One motor race held at Imola on 28 April 1991.]
Action 1: Verify[The Footwork FA12 was intended to start the season.]
Observation 1: [True.]
Transfer 1: [The Footwork FA12 finally debuted at the San Marino Grand Prix, a Formula One motor race held at Imola on 28 April 1991.]
Action 2: Verify[The Footwork FA12 finally debuted at the San Marino Grand Prix.]
Observation 2: [True.]
Transfer 2: [The San Marino Grand Prix was a Formula One motor race held at Imola on 28 April 1991.]
Action 3: Verify[The San Marino Grand Prix was a Formula One motor race held at Imola on 28 April 1991.]
Observation 3: [True.]
Transfer 3: [True.]
Action 4: End[supports]

# Correct Rationale 3
Rationale:
Claim: [SkyHigh Mount Dandenong (formerly Mount Dandenong Observatory) is a restaurant located on top of Mount Dandenong, Victoria, Australia.]
Action 1: Verify[SkyHigh Mount Dandenong is a restaurant located on top of Mount Dandenong, Victoria, Australia.]
Observation 1: [True.]
Transfer 1: [SkyHigh Mount Dandenong is formerly known as Mount Dandenong Observatory.]
Action 2: Verify[SkyHigh Mount Dandenong is formerly known as Mount Dandenong Observatory.]
Observation 2: [True.]
Action 3: End[supports]

# Correct Rationale 4
Rationale:
Claim: [The Obsessed of Catule a Portuguese film from Brazil was written and produced by Anselmo Duarte]                                                
Action 1: Verify[The Obsessed of Catule is a Portuguese film from Brazil.]                                                                              
Observation 1: [True.]                                                                                                                                  
Transfer 1: [The Obsessed of Catule was written and produced by Anselmo Duarte.]                                                                        
Action 2: Verify[The Obsessed of Catule was written by Anselmo Duarte.]                                                                                 
Observation 2: [False.]                                                    
Transfer 2: [False.]                                                                                                                                    
Action 3: End[refutes]

# Explain
Transfer 2 is already verified. The Transfer 2 is [False.], Action 3 should be End[refutes].

# Rationale need to be generate.
Claim: [{claim}]
Label: [{label}]
Evidence: [{evidence}]
Rationale: "<you need to generate>"
Please only response the "Rationale""'''
    print(len(prompts))
    generated_text = generate(client, prompts)
    return generated_text


def main():
    with open(args.file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    if args.seed > 0:
        random.seed(args.seed)
        random.shuffle(data)
    client = OpenAI(api_key=args.api_key, base_url=args.url)

    if args.start:
        data = data[args.start:]
    if args.length:
        data = data[:args.length]
    res = []
    num = 0
    for idx, entry in enumerate(tqdm(data)):
        claim = entry['claim']
        label = entry['label']
        evidence = entry['evidence']
        try:
            entry['rationale'] = construct(client, claim, label, evidence)
        except:
            num += 1
            entry['rationale'] = 'error'
        res.append(entry)
    print('error num: ' + str(num))
    with open(f'{args.save_path}', 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=4)


def parser_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file_path", type=str, required=True)
    parser.add_argument("--save_path", type=str, required=True)
    parser.add_argument('--start', type=int, default=None)
    parser.add_argument("--length", type=int, default=None)
    parser.add_argument("--seed", type=int, default=-1)
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--url", type=str, required=True)
    parser.add_argument("--api_key", type=str, required=True)
    return parser.parse_args()


def single(claim, label, evidence):
    client = OpenAI(api_key=args.api_key, base_url=args.url)
    print(construct(client, claim, label, evidence))


if __name__ == "__main__":
    args = parser_args()
    # claim = 'The 247 Cherry building is adjacent to the building that is 2 times higher than Time Warner Center.'
    # label = 'refutes'
    # evidence = "247 Cherry is a seventy seven story residential building under development in the Lower East Side neighborhood of Manhattan, in New York City. The building was designed by SHoP Architects, and is being developed by JDS Development Group. Renderings for the building were first released in April 2016. The building will be adjacent One Manhattan Square.\nOne Manhattan Square (also known as 227 Cherry Street or 250 South Street) is a residential skyscraper project being developed by Extell Development Company in Two Bridges, Manhattan, New York City. The project is being built on the site of a former Pathmark grocery store, which was demolished in 2014. The building will stand 80 stories or 850 feet (259 m) above the street, and will possibly have a new supermarket in the tower's base. Once completed, the building will stand out significantly within the context of the neighborhood, the next highest structure being the Manhattan Bridge at roughy 30 stories (102 m) in height. A 13-story affordable housing component will be located separately on-site from the main tower, and completion is currently expected in 2019.\nTime Warner Center is a mixed use (office/commercial and residential) twin-tower building in New York City. Developed by The Related Companies and AREA Property Partners (formerly known as Apollo Real Estate Advisors), its design by David Childs and Mustafa Kemal Abadan of Skidmore, Owings & Merrill, consists of two 750 ft twin towers bridged by a multi-story atrium containing upscale retail shops. Construction began in November 2000, following the demolition of the New York Coliseum, and a topping-out ceremony was held on February 27, 2003. The property had the highest-listed market value in New York City, $1.1 billion, in 2006. Originally constructed as the AOL Time Warner Center, the building encircles the western side of Columbus Circle and straddles the border between Midtown and the Upper West Side. The total floor area of 2.8 e6ft2 is occupied by office space (notably the offices of Time Warner and an R&D Center for VMware), residential condominiums, and the Mandarin Oriental, New York hotel. The Shops at Columbus Circle is an upscale shopping mall located in a curving arcade at the base of the building, with a large Whole Foods Market grocery store on the lower level."
    # single(claim, label, evidence)
    main()

'''
PYTHONPATH=./ python src/distillation.py \
    --file_path ./FC_datasets/FEVEROUS/claims/train.json \
    --save_path ./results/tmp3 \
    --start 0 \
    --length 10 \
    --api_key sk-664878c9c031401fa413851d9354dd7c \
    --seed 11 \
    --model deepseek-coder \
    --url https://api.deepseek.com
    
PYTHONPATH=./ python src/distillation.py \
    --file_path /data/lvxiucheng/caochengyu/Iter/FC_datasets/HOVER/claims/train.json \
    --save_path ./results/tmp2 \
    --api_key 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 \
    --model gpt-4o-mini \
    --url https://api.openai.com/v1 \
    --length 1
'''