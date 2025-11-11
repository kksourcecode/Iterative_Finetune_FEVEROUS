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


def classify(client, model_response):
    prompts = f'''You need to point out the errors in the fact-checking process:
1. Ambiguous query
    The query is not ambiguous, the extern QA model cannot answer it.
Example:
    Claim: [The high security prison holding one of the two arrestees in the 18 September 2014 counter-terrorism raid opened in the year 2001.]
    Action 1: Query[What is the name of the high security prison?]
    Observation 1: [Viyyur High Security Prison]
    ...
Explain:
    The query does not specify which high-security prison it is referring to. The claim mentions "the high-security prison holding one of the two arrestees in the 18 September 2014 counter-terrorism raid," but the query does not include this crucial context. There could be multiple high-security prisons, and without specifying which one relates to the arrestees mentioned, the query remains vague.
2. Wrong Observation
    The query is clear and specific, but the response from the QA model is wrong.
Example:
    Claim: [Martin O'Neill replaced the manager of the Aston Villa that began at Aston Villa Football Club.]
    Action 1: Query[Who was the manager of Aston Villa that Martin O'Neill replaced]
    Observation 1: [David O'Leary was the manager of Aston Villa that Martin O'Neill replaced.]
    Transfer 1: [Martin O'Neill replaced David O'Leary as the manager of Aston Villa.]
    Action 2: Verify[David O'Leary began his managerial career at Aston Villa Football Club]
    Observation 2: [False]
    Transfer 2: [False.]
    Action 3: End[refutes]
Explain:
    The verification process is logically rigorous, but the verification result is wrong. The only possible reason is that the Observation is wrong.
3. Error Transfer
    The model did not correctly utilize the information from Observation i to simplify Transfer i-1, resulting in an incorrect Transfer i.
Example:
    Claim: [Reimar Horten helped initially design the Gotha Go 229 and later died in Argentina in 1994.]
    Action 1: Query[Who helped initially design the Gotha Go 229?]
    Observation 1: [Reimar and Walter Horten helped initially design the Gotha Go 229.]
    Transfer 1: [Reimar Horten and Walter Horten later died in Argentina in 1994.]
    ...
Explain:
    The verification process contains a logical mistake in Transfer 1.
    Here, the process mistakenly assumes that the "later died in Argentina in 1994" part of the claim applies to both Reimar and Walter Horten. However, the original claim only states that Reimar Horten died in Argentina in 1994, not Walter. The correct transfer should only carry forward the information specifically about Reimar Horten, not Walter.
    Correct Transfer: "Reimar Horten later died in Argentina in 1994."
4. Error Format
    The fact-checking process is not end with "End[refutes]" or "End[supports]"
Example:
    Claim: [The American casting director, voice director, and voice actress, Andrea Romano, worked on this film. It was released after one of the films Matthias Lechner art directed.]
    Action 1: Query[Which film did Andrea Romano work on?]
    Observation 1: [Andrea Romano worked on various films including "Tiny Toon Adventures", "Animaniacs", "Freakazoid", "Pinky and the Brain", "Teen Titans", "The Legend of Korra", "Static Shock", "Justice League", "Justice League Unlimited", "Batman Beyond", "Phineas and Ferb", and multiple Warner Bros. Animation/DC Comics direct-to-video films such as "Wonder Woman".]
    Transfer 1: [One of the films Matthias Lechner art directed was released after one of the films Andrea Romano worked on.]
    Action 2: Query[Which film was art directed by Matthias Lechner?]
    Observation 2: [Zootopia, Help! I'm a Fish, Escape from Planet Earth, and Laura's Star were art directed by Matthias Lechner.]
    Transfer 2: [One of the films Andrea Romano worked on was released after one of the films Matthias Lechner art directed.]
    ...
    Action 9: Query[Which film was released after "Joker"?]
    Observation 9: ["Joker" was the last film Bahadoor appeared in, which was released after his death.]
    Transfer 9: [One of the films Andrea Romano worked on was released after "Joker".]
    Action 9: Query[Which film was released after "Joker"?]
Explain:
    The fact-checking process exceeded the maximum number of iterations and does not end with "End[refutes]" or "End[supports]"
Below is an explanation of the fact-checking process keys:
    Claim: The input claim need to verify.
    Action: Query the information, Verify the part of the claim and end the verification process.
    Observation: This is not the verification part, but the result of the Action.
    Transfer: Use the information from Observation to remove the verified part or perform reference resolution.

A perfect fact-checking process should be:
Example:
    Claim: [The singer who duets with the replacement of Hugh Whitaker is Norther Irish. That song by the duo pushed Choke (album) to number 2 in the charts.]
    Action 1: Query[Who is the replacement for Hugh Whitaker?]
    Observation 1: [Dave Hemingway.]
    Transfer 1: [The singer who duets with Dave Hemingway is Norther Irish. That song by the duo pushed Choke (album) to number 2 in the charts.]
    Action 2: Query[Which singer duets with Dave Hemingway?]
    Observation 2: [Briana Corrigan.]
    Transfer 2: [Briana Corrigan is Norther Irish. A duet between Dave Hemingway and Briana Corrigan pushed Choke (album) to number 2 in the charts.]
    Action 3: Verify[Briana Corrigan is Norther Irish.]
    Observation 3: [True.]
    Transfer 3: [A duet between Dave Hemingway and Briana Corrigan pushed Choke (album) to number 2 in the charts.]
    Action 4: Query[Which song duet between Dave Hemingway and Briana Corrigan?]
    Observation 4: ["A Little Time" is the song by The Beautiful South, a duet between Dave Hemingway and Briana Corrigan.]
    Transfer 4: ["A Little Time" pushed Choke (album) to number 2 in the charts.]
    Action 5: Verify["A Little Time" pushed Choke (album) to number 2 in the charts.]
    Observation 5: [True.]
    Transfer 5: [True.]
    Action 6: End[supports]
Explain:
    Every iteration have 3 step which is Action, Observation, Transfer.
    The fact-checking process is end with End[supports].
    Every Query and Verify is clear and specific.
    Every Transfer is correctly use the information from the Observation to simplify the last Transfer.
    
fact-checking process to be check: 
{model_response}
Please Simply response with "ERROR: " followed by a python list whose item should be "Ambiguous query" or "Wrong Observation" or "Error Transfer" or "Error Format".""'''
    generated_text = generate(client, prompts)
    match = re.search(r'ERROR: (\w+)', generated_text)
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
        if entry['prediction'] == entry['gold']:
            entry['error_class'] = entry['generate_text'] = 'None'
        else:
            try:
                entry['error_class'], entry['generate_text'] = classify(client, entry[args.dataset_text_field])
            except:
                num += 1
                entry['error_class'] = entry['generate_text'] = 'error'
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
python src/analysis.py \
    --file_path /home/caochengyu/Iter/results/iter/HOVER_V=1_N=-1_Llama3.1-8b_iteration_dev_vn10.json \
    --save_path ./results/iter/analyzed_llama3.1.json \
    --api_key  \
    --model deepseek-coder \
    --url https://api.deepseek.com \
    --dataset_text_field rationale 
    
python src/analysis.py \
    --file_path /home/caochengyu/Iter/results/iter/HOVER_V=1_N=-1_Llama3.1-8b_iteration_dev_v10.json \
    --save_path ./results/iter/analyzed_llama3.1_noTransfer.json \
    --api_key  \
    --model deepseek-coder \
    --url https://api.deepseek.com \
    --dataset_text_field rationale 

python src/analysis.py \
    --file_path /home/caochengyu/Iter/results/iter/HOVER_V=1_N=-1_Llama3.1-8b_iteration_dev_vD1_llama3.json \
    --save_path ./results/iter/analyzed_llama3.1_distall.json \
    --api_key  \
    --model deepseek-coder \
    --url https://api.deepseek.com \
    --dataset_text_field rationale
    
python src/analysis.py \
    --file_path /home/caochengyu/Iter/results/iter/HOVER_V=1_N=-1_Llama3.1-8b_iteration_dev_vT10.json \
    --save_path ./results/iter/analyzed_T5.json \
    --api_key  \
    --model deepseek-coder \
    --url https://api.deepseek.com \
    --dataset_text_field rationale  

python src/analysis.py \
    --file_path /home/caochengyu/Iter/results/iter/HOVER_V=1_N=-1_Llama3.1-8b_iteration_dev_vTn10.json \
    --save_path ./results/iter/analyzed_T5_noTransfer.json \
    --api_key  \
    --model deepseek-coder \
    --url https://api.deepseek.com \
    --dataset_text_field rationale
    
python src/analysis.py \
    --file_path /home/caochengyu/Iter/results/iter/HOVER_V=1_N=-1_Llama3.1-8b_iteration_dev_vD1_T5.json \
    --save_path ./results/iter/analyzed_T5_distall.json \
    --api_key  \
    --model deepseek-coder \
    --url https://api.deepseek.com \
    --dataset_text_field rationale
    
python src/analysis.py \
    --file_path /home/caochengyu/Iter/results/iter/HOVER_V=1_N=-1_Llama3.1-8b_iteration_dev_vd10.json \
    --save_path ./results/iter/analyzed_deepseek.json \
    --api_key  \
    --model deepseek-coder \
    --url https://api.deepseek.com \
    --dataset_text_field rationale  

python src/analysis.py \
    --file_path /home/caochengyu/Iter/results/iter/HOVER_V=1_N=-1_Llama3.1-8b_iteration_dev_vdn10.json \
    --save_path ./results/iter/analyzed_deepseek_noTransfer.json \
    --api_key  \
    --model deepseek-coder \
    --url https://api.deepseek.com \
    --dataset_text_field rationale
    
python src/analysis.py \
    --file_path /home/caochengyu/Iter/results/iter/HOVER_V=1_N=-1_Llama3.1-8b_iteration_dev_vD1_deepseek.json \
    --save_path ./results/iter/analyzed_deepseek_distall.json \
    --api_key  \
    --model deepseek-coder \
    --url https://api.deepseek.com \
    --dataset_text_field rationale  
'''