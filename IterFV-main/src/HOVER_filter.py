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
Action: Query the information, Verify the part of the claim and end the verification process.
Observation: This is not the verification part, but the result of the Action.
Transfer: Use the information from Observation to remove the verified part or perform reference resolution.

Bad Example 1:
    Claim: [The Lithuanian-Canadian anthropologist, primatologist, conservationist, ethologist, and author that was chosen by Dian Fossey, along with Jane Goodall, Dian Fossey to study hominids in their natural environments was Birutė Marija Filomena Galdikas.]
    Action 1: Verify[Birutė Marija Filomena Galdikas was chosen by Dian Fossey to study hominids in their natural environments.]
    Observation 1: [False. According to the text, Birutė Galdikas was chosen by Louis Leakey, not Dian Fossey.]
    Transfer 1: 0
    Action 2: End[refutes]
Explain 1:
    The format of 'Transfer 1: 0' is incorrect, the correct format should be 'Transfer 1: [False]'. so this fact-checking process is bad.
Bad Example 2:
    Claim: [The female star of Suburbicon also played the role of an emotionally troubled woman in the early 2000s Oscar winning movie.]
    Action 1: Query[Who is the female star of Suburbicon?]
    Observation 1: [The female stars of the 2017 film Suburbicon are Julianne Moore and also possibly others, but the question does not specify.]
    Transfer 1: The female star of Suburbicon also played the role of an emotionally troubled woman in the early 2000s Oscar winning movie.]
    Action 2: Query[Which female star of Suburbicon also played the role of an emotionally troubled woman in the early 2000s Oscar winning movie?]
    Observation 2: [There is no information in the text that links the female star of Suburbicon to an Oscar-winning movie.]
    Transfer 2: There is no information in the text that links the female star of Suburbicon to an Oscar-winning movie.]
    Action 3: End[refutes]
Explain 2:
    The format of 'Transfer 1: The female ...]' is incorrect, the correct format should be 'Transfer 1: [The female ...]'.
    'Transfer 1' is Error, 'Julianne Moore' should replace 'The female star of Suburbicon'
    The query in Action 2 is multi-hop, resulting in no information being found.
    'Transfer 2' should be '[False]'
Bad Example 3:
    Claim: [The actor played one of the fathers on Cybill. He starred alongside John Richard Schneider in a television series.]
    Action 1: Query[Which actor played one of the fathers on Cybill?]
    Observation 1: [Alan Rosenberg and Tom Wopat played the respective fathers of Cybill's daughters on the show Cybill.]
    Transfer 1: [Alan Rosenberg and Tom Wopat starred alongside John Richard Schneider in a television series.]
    Action 2: Verify[Alan Rosenberg starred alongside John Richard Schneider in a television series.]
    Observation 2: [False.]
    Transfer 2: [Tom Wopat starred alongside John Richard Schneider in a television series.]
    Action 3: Verify[Tom Wopat starred alongside John Richard Schneider in a television series.]
    Observation 3: [True.]
    Transfer 3: [False.]
    Action 4: End[refutes]
Explain 3:
    The 'Transfer 1' is error, Alan Rosenberg and Tom Wopat, only one of them needs to meet the condition.
    The correct 'Transfer 1' is 'Alan Rosenberg or Tom Wopat starred alongside John Richard Schneider in a television series.'.
    The 'Action 4' is End[supports]
Bad Example 4:
    Claim: [An American television series that is a remake of the British series with the same name is set in Chicago. The singer of I Don't Do Surprises was part of it.]
    Action 1: Query[What is the name of the American television series?]
    Observation 1: [The American television series mentioned in the text are: \"What Not to Wear\", \"What You Need\", \"What Would Shakespeare Do\", \"My Name Is Will\", \"Teacher's Pet\", \"\", \"What's It Worth?\", \"What's Happening!!\", and \"What's Happening Now!!\".]
Explain:
    Query is not clear, leading to Observation ERROR. so this fact-checking process is bad.
Bad Example 5:
    Claim: [Carnegie Hall Tower is located in the same city as Staten Island.]
    Action 1: Query[Where is Carnegie Hall Tower located]
    Observation 1: [Carnegie Hall Tower is located on 57th Street in New York City.]
    Transfer 1: [Staten Island is located in the same city as Carnegie Hall Tower.]
    Action 2: Query[Is Staten Island located in the same city as Carnegie Hall Tower]
    Observation 2: [Yes, Staten Island is located in the same city as Carnegie Hall Tower, which is New York City.]
    Transfer 2: [True.]
    Action 3: End[supports]
Explain:
    'Transfer 1' is ERROR, the 'Transfer 1' should be 'Staten Island is located in New York City'

Good Example:
    Claim: [The singer who duets with the replacement of Hugh Whitaker is Norther Irish. That song by the duo pushed Choke (album) to number 2 in the charts.]
    Action 1: Query[Who is the replacement for Hugh Whitaker?]
    Observation 1: [Dave Hemingway. ]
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
Good Example:
    Claim: [Good Enough is song written by a lead vocalist and produced by Dobro. The lead vocalist had a longer career than Jimi Hendrix.]
    Action 1: Query[Who is the lead vocalist of the Good Enough?]
    Observation 1: [The lead vocalist of the song "Good Enough" by Evanescence is Amy Lee.]
    Transfer 1: [Good Enough is song written by Amy Lee and produced by Dobro. Amy Lee had a longer career than Jimi Hendrix.]
    Action 2: Verify[Good Enough is song written by Amy Lee.]
    Observation 2: [True.]
    Transfer 2: [Good Enough is song produced by Dobro. Amy Lee had a longer career than Jimi Hendrix.]
    Action 3: Verify[Good Enough is song produced by Dobro.]
    Observation 3: [False, according to the text, "Good Enough" was produced by Dave Fortman, not Dobro.]
    Transfer 3: [False.]
    Action 4: End[refutes]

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