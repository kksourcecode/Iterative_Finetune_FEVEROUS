import argparse
import json
import re

from openai import OpenAI
from tqdm import tqdm


def generate(client, text):
    response = client.chat.completions.create(
        model=args.model,
        messages=[
            {"role": "system", "content": "You are a helpful assistant"},
            {"role": "user", "content": f"{text}"},
        ],
        stream=False
    )
    print(response.choices[0].message.content)
    return response.choices[0].message.content


def score(client, model_response):
    prompts = f'''You need to evaluate the fact-checking process of the model through continuous interaction with the environment. The answer is correct, but the reasoning process may be wrong.
Below is an explanation of the fact-checking process keys:
Claim: The input claim need to verify.
Action: Verify the part of the claim or end the verification process.
Observation: This is not the verification part, but the result of the Action.
Transfer {{i}}: Use the Observation {{i}} information to remove the verified part of the Transfer {{i - 1}}.


Bad Example 1:
    Claim: [The Obsessed of Catule a Portuguese film from Brazil was written and produced by Anselmo Duarte]                                                
    Action 1: Verify[The Obsessed of Catule is a Portuguese film from Brazil.]                                                                              
    Observation 1: [True.]                                                                                                                                  
    Transfer 1: [The Obsessed of Catule was written and produced by Anselmo Duarte.]                                                                        
    Action 2: Verify[The Obsessed of Catule was written by Anselmo Duarte.]                                                                                 
    Observation 2: [False.]                                                                                                                                 
    Transfer 2: [The Obsessed of Catule was produced by Anselmo Duarte.]                                                                                    
    Action 3: Verify[The Obsessed of Catule was produced by Anselmo Duarte.]                                                                                
    Observation 3: [False.]                                                                                                                                 
    Transfer 3: [False.]                                                                                                                                    
    Action 4: End[refutes]
Explain 1:
    Transfer 2 is already verified, so the Transfer 2 is [False], Action 3 is End[refutes]
Bad Example 2:
    Claim: [LGBT rights in Oregon is illegal and is considered marriage of two people of the same sex or gender, entered into in a civil or religious ceremony.]
    Action 1: Verify[Same-sex sexual activity is legal in Oregon.]                                                                                          
    Observation 1: [True.]                                                                                                                                  
    Transfer 1: [LGBT rights in Oregon is not illegal. Same-sex marriage has been legal in the state since May 2014 when a federal judge declared the state's ban on such marriages unconstitutional.]
    Action 2: Verify[Same-sex marriage has been legal in Oregon since May 2014.]                                                                            
    Observation 2: [True.]                                                                                                                                  
    Transfer 2: [LGBT rights in Oregon is not illegal and includes the legality of same-sex marriage.]                                                      
    Action 3: End[refutes]
Explain 2:
    Transfer 1 is Error, Action 1 verified 'Same-sex sexual activity is legal in Oregon.' which refutes the claim, so the Transfer 1 is [False.] and Action 2 is End[refutes]
Bad Example 3:
    Claim: [The Obsessed of Catule a Portuguese film from Brazil was written and produced by Anselmo Duarte]
    Action 1: Verify[The Obsessed of Catule is a Portuguese film from Brazil.]
    Observation 1: [True.]
    Transfer 1: [The Obsessed of Catule was written and produced by Anselmo Duarte.]
    Action 2: Verify[The Obsessed of Catule was written by Anselmo Duarte.]
    Observation 2: [False.]
    Transfer 2: [The Obsessed of Catule was produced by Anselmo Duarte.]
    Action 3: Verify[The Obsessed of Catule was produced by Anselmo Duarte.]
    Observation 3: [False.]
    Transfer 3: [False.]
    Action 4: End[refutes]
Explain 3:
    'Transfer 2' is already verified in 'Action 1', so the 'Transfer 2' is [False], Action 3 is End[refutes]
Bad Example 4:
    Claim: [Love Always, the debut album of American R&B duo K-Ci & JoJo, has never been released in cassette format.]
    Action 1: Verify[Love Always, the debut album of American R&B duo K-Ci & JoJo, was released in cassette format.]
    Observation 1: [True.]
    Transfer 1: [False.]
    Action 2: End[refutes]
Explain:
    Transfer 1 is 'error', The 'Observation 1' is [True], but 'Action 2' is End[refutes].
Bad Example 5:
    Claim: [Give a Little was released a year after it was announced.]
    Action 1: Verify[Give a Little was announced on January 13, 2011.]
    Observation 1: [True.]
    Transfer 1: [Give a Little was released on April 05, 2011.]
    Action 2: Verify[Give a Little was released on April 05, 2011.]
    Observation 2: [True.]
    Transfer 2: [The time between the announcement on January 13, 2011, and the release on April 05, 2011, is less than a year.]
    Action 3: Verify[The time between the announcement on January 13, 2011, and the release on April 05, 2011, is less than a year.]
    Observation 3: [True.]
    Transfer 3: [False.]
    Action 4: End[refutes]
Explain:
    The verification process is confusing and the logic is not clear. We don't know when 'Give a Little' is announced and when it is released.

Good Example:
    Claim: [Ifor Bowen Lloyd was educated at Winchester (an independent boarding school for boys in the British public school tradition) and Exeter College, Oxford where he was a member of the Library Committee of the Oxford Union Society, as well as, received a BA in Modern History in 1924.]
    Action 1: Verify[Ifor Bowen Lloyd was educated at Winchester and Exeter College, Oxford.]
    Observation 1: [True.]
    Transfer 1: [Winchester is an independent boarding school for boys in the British public school tradition. While at Oxford, Ifor Bowen Lloyd was a member of the Library Committee of the Oxford Union Society. Ifor Bowen Lloyd received a BA in Modern History in 1924 at Oxford.]
    Action 2: Verify[Winchester is an independent boarding school for boys in the British public school tradition.]
    Observation 2: [True.]
    Transfer 2: [While at Oxford, Ifor Bowen Lloyd was a member of the Library Committee of the Oxford Union Society. Ifor Bowen Lloyd received a BA in Modern History in 1924 at Oxford.]
    Action 3: Verify[While at Oxford, Ifor Bowen Lloyd was a member of the Library Committee of the Oxford Union Society.]
    Observation 3: [True.]
    Transfer 3: [Ifor Bowen Lloyd received a BA in Modern History in 1924 at Oxford.]
    Action 4: Verify[Ifor Bowen Lloyd received a BA in Modern History in 1924 at Oxford.]
    Observation 4: [True.]
    Action 5: End[supports]
Good Example:
    Claim: [During the 2014 Arab Junior Athletics Championships, Algeria won more medals than Bahrain and Egypt.]
    Action 1: Verify[During the 2014 Arab Junior Athletics Championships, Algeria won more medals than Bahrain.]
    Observation 1: [True.]
    Transfer 1: [During the 2014 Arab Junior Athletics Championships, Algeria won more medals than Egypt.]
    Action 2: Verify[During the 2014 Arab Junior Athletics Championships, Algeria won more medals than Egypt.]
    Observation 2: [False.]
    Transfer 2: [False.]
    Action 3: End[refutes]

Response to be evaluated: 
{model_response}
Please Simply response with "Final Evaluation: ” followed by the "good" or "bad"'''
    generated_text = generate(client, prompts)
    match = re.search(r'Final Evaluation: (\w+)', generated_text)
    result = 'error'
    if match:
        result = match.group(1)
    return result, generated_text


def main():
    with open(args.file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    client = OpenAI(api_key=args.api_key, base_url=args.url)

    res = []
    num = 0
    for idx, entry in enumerate(tqdm(data)):
        try:
            entry['evaluation'], entry['generate_text'] = score(client, entry[args.dataset_text_field])
        except:
            num += 1
            entry['evaluation'] = entry['generate_text'] = 'error'
        res.append(entry)
    print('error num: ' + str(num))
    with open(args.save_path, 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=4)


def parser_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file_path", type=str, required=True)
    parser.add_argument("--save_path", type=str, required=True)
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--url", type=str, required=True)
    parser.add_argument("--api_key", type=str, required=True)
    parser.add_argument("--dataset_text_field", type=str, default="rationale")
    return parser.parse_args()


if __name__ == "__main__":
    args = parser_args()
    main()

'''
PYTHONPATH=./ python src/HOVER_filter.py \
    --file_path ./results/iter/STaR-2/HOVER_V=1_N=4000_Llama3-8b_vT2_tmp.json \
    --save_path ./results/tmp.json \
    --api_key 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 \
    --model gpt-4o-mini
    --url https://api.openai.com/v1
    --dataset_text_field rationale

PYTHONPATH=./ python src/HOVER_filter.py \
    --file_path ./results/iter/STaR-2/HOVER_V=1_N=4000_Llama3-8b_vT2_tmp.json \
    --save_path ./results/iter/STaR-2/HOVER_V=1_N=4000_Llama3-8b_vT2_filter.json \
    --api_key sk-664878c9c031401fa413851d9354dd7c \
    --model deepseek-chat
    --url https://api.deepseek.com
    --dataset_text_field rationale

PYTHONPATH=./ python src/HOVER_filter.py \
    --file_path ./results/iter/STaR-7/HOVER_V=1_N=4000_deepseek_iteration_train_vg10.json \
    --save_path ./results/iter/STaR-7/HOVER_V=1_N=4000_deepseek_vT1_train.json \
    --api_key sk-664878c9c031401fa413851d9354dd7c \
    --model deepseek-chat \
    --url https://api.deepseek.com \
    --dataset_text_field rationale

huggingface-cli download --resume-download meta-llama/Meta-Llama-3.1-8B-Instruct --local-dir Meta-Llama-3.1-8B-Instruct/ 
'''