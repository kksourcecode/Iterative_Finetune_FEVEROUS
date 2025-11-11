import argparse
import os
import json
import random
import re

from tqdm import tqdm

from src.utils import gen_sub_dataset
from src.models import HuggingfaceModel, VllmModel, DeepSeekModel, T5_Question_Answering
from src.models import QaModel
from src.prompt_loader import Prompt_Loader


class IterationQuery:
    def __init__(self):
        self.data_path = args.data_path
        self.dataset_name = args.dataset_name
        self.model_name = args.model_name
        self.save_path = args.save_path
        self.num_vote = args.num_vote
        self.num_eval = args.num_eval_samples
        self.split = args.split
        self.save_tag = args.save_tag
        self.max_new_tokens = args.max_new_tokens
        self.peft_model = args.peft_model
        self.old = args.old
        self.gold = args.gold
        self.given_full_path = args.given_full_path
        self.general = args.general
        self.transfer = not args.no_transfer
        self.api_key = args.api_key
        self.url = args.url
        self.model_type = args.model_type

        self.error = []

        # iterate model
        if self.model_name == 'deepseek':
            self.model = DeepSeekModel(api_key=self.api_key, url=self.url, model_type=self.model_type)
        elif args.vllm:
            self.model = VllmModel(model_name=args.model_name
                                   , do_sample=args.do_sample
                                   , peft_model=args.peft_model
                                   , quantization=args.quantization)
        else:
            self.model = HuggingfaceModel(model_name=args.model_name, do_sample=args.do_sample)
        self.QA_module = self.gen_qa_model()
        self.prompt_loader = Prompt_Loader(task='iterative_qa', version=args.iter_prompts_version)

    def gen_qa_model(self):
        if args.qa_model == 'deepseek':
            qa_model = QaModel(DeepSeekModel(api_key=self.api_key, url=self.url, model_type=self.model_type)
                               , f'./FC_datasets/{self.dataset_name}/corpus/index'
                               , args.num_retrieved
                               , args.max_evidence_length
                               , args.rewrite_prompts_version)
        elif args.qa_model:
            qa_model = T5_Question_Answering(args.qa_model
                                             , f'./FC_datasets/{self.dataset_name}/corpus/index'
                                             , args.num_retrieved
                                             , args.max_evidence_length)
        else:
            qa_model = QaModel(self.model
                               , f'./FC_datasets/{self.dataset_name}/corpus/index'
                               , args.num_retrieved
                               , args.max_evidence_length
                               , args.rewrite_prompts_version)
        return qa_model

    def batch_inference(self, batch_size=10):
        # create output_dir
        if not os.path.exists(self.save_path):
            os.makedirs(self.save_path)

        # load dataset
        with open(os.path.join(self.data_path, self.dataset_name, 'claims', self.split + '.json'), 'r') as f:
            raw_dataset = json.load(f)
        if self.given_full_path:
            with open(self.given_full_path, 'r', encoding='utf-8') as f:
                filter_dataset = json.load(f)
            filter_set = set()
            for entry in filter_dataset:
                filter_set.add(entry['id'])
            raw_dataset = [en for en in raw_dataset if en['id'] in filter_set]
        if self.num_eval > 0:
            if args.seed > 0:
                random.seed(args.seed)
                random.shuffle(raw_dataset)
            print()
            raw_dataset = gen_sub_dataset(raw_dataset, self.num_eval)
            if args.seed > 0:
                random.shuffle(raw_dataset)
        print(f"Loaded {len(raw_dataset)} examples from {self.dataset_name} {self.split}.json set.")

        outputs = []
        dataset_chunks = [raw_dataset[i:i + batch_size] for i in range(0, len(raw_dataset), batch_size)]

        # initialize empty results
        result_dict = {}
        for idx, sample in enumerate(raw_dataset):
            result = {'idx': idx,
                      'id': sample['id'],
                      'claim': sample['claim'],
                      'gold': sample['label'],
                      }
            result_dict[sample['id']] = result

        # for each iteration
        for iteration in range(self.num_vote):
            print(f"Generating programs for iteration {iteration + 1}...")
            # for each chunk
            for chunk in tqdm(dataset_chunks):
                # create prompt
                for example in chunk:
                    example['full_prompt'] = self.prompt_loader.iter_prompt_construction(example['claim']
                                                                                         , example['label']
                                                                                         , self.dataset_name)
                batch_outputs = self.batch_iterative_qa(chunk)
                for example, output in zip(chunk, batch_outputs):
                    result_dict[example['id']].update(output)

        print(f"Generated {len(result_dict)} examples.")
        # create outputs
        for key in result_dict:
            outputs.append(result_dict[key])
        sorted_outputs = sorted(outputs, key=lambda x: x['idx'])

        # save outputs
        with open(os.path.join(self.save_path,
                               f'{self.dataset_name}_V={self.num_vote}_N={self.num_eval}_{self.model_name}_iteration_{self.split}_v{self.save_tag}.json'),
                  'w') as f:
            json.dump(sorted_outputs, f, indent=2, ensure_ascii=False)
        print(self.error)

    def batch_iterative_qa(self, batch):
        result = []
        for idx, entry in enumerate(batch):
            try:
                if args.old:
                    save = self.single_iterative_qa_old(entry)
                else:
                    save = self.single_iterative_qa(entry)
            except:
                save = {'prediction': 'infer_error', 'rationale': ""}
                self.error.append(entry)
            result.append(save)
            print(save)
            print(f'gold {entry["label"]}')

        return result

    def single_iterative_qa_old(self, entry):
        prompt = entry['full_prompt']
        tmp_prompt = prompt
        save = {}
        for i in range(1, 10):
            thought = self.model.generate(tmp_prompt + f"Thought {i}:"
                                          , max_new_tokens=self.max_new_tokens
                                          , enable_lora=True
                                          , stops=[f'\n']).strip()
            action = self.model.generate(tmp_prompt + f"Thought {i}: {thought}\nAction {i}:"
                                         , max_new_tokens=self.max_new_tokens
                                         , enable_lora=True
                                         , stops=[f'\n']).strip()

            if action.startswith('Query['):
                p1 = re.compile(f'Query\[(.*)]', re.S)
                try:
                    query = re.findall(p1, action)[0]
                except:
                    query = action.split('Query[', 1)[1]
                answer = self.QA_module.predict(query)
                step_str = f"Thought {i}: {thought}\nAction {i}: Query[{query}]\nObservation {i}: {answer['answer_text']}\n"
                tmp_prompt += step_str
            elif action.startswith('Verify['):
                p1 = re.compile(f'Verify\[(.*)]', re.S)
                try:
                    claim = re.findall(p1, action)[0]
                except:
                    claim = action.split('Verify[', 1)[1]
                answer = self.QA_module.verify(claim)
                step_str = f"Thought {i}: {thought}\nAction {i}: Verify[{claim}]\nObservation {i}: {answer['answer_text']}\n"
                tmp_prompt += step_str
            elif action.startswith('End['):
                p1 = re.compile(f'End\[(.*)]', re.S)
                try:
                    label = re.findall(p1, action)[0]
                    save['prediction'] = label.strip().split('\n')[0]
                except:
                    label = 'none'
                    save['prediction'] = 'none'
                step_str = f"Thought {i}: {thought}\nAction {i}: End[{label}]"
                tmp_prompt += step_str
                break
            else:
                step_str = f"Thought {i}: {thought}\nAction {i}: {action}"
                tmp_prompt += step_str
                save['prediction'] = 'none'
                break
            if i == 10:
                save['prediction'] = 'none'
                step_str = f"Thought {i}: {thought}\nAction {i}: {action}"
                tmp_prompt += step_str
                break

        output = tmp_prompt.split(prompt, 1)[1]
        tmp_claim = prompt.strip().split('\n')[-1]
        save['rationale'] = tmp_claim + '\n' + output
        print(save)
        return save

    def single_iterative_qa(self, entry):
        prompt = entry['full_prompt']
        tmp_prompt = prompt
        save = {}
        ob_history = ""
        for i in range(1, 10):
            if self.general:
                action = self.model.generate(tmp_prompt + f"Action {i}: "
                                                  , max_new_tokens=self.max_new_tokens
                                                  , enable_lora=True if self.peft_model else False
                                                  , stops=[f'\n', ']']).strip()
            else:
                action = self.model.chat_generate(tmp_prompt + f"Action {i}: "
                                                  , max_new_tokens=self.max_new_tokens
                                                  , enable_lora=True if self.peft_model else False
                                                  , stops=[f'\n', ']']).strip()
            # 格式设置
            action = action.strip()
            if not action.endswith(']'):
                action = action + ']'

            if action.startswith(f'Action {i}:'):
                action = action.split(f'Action {i}:')[1].strip()
            if action.startswith('Query['):
                p1 = re.compile(f'Query\[(.*)]', re.S)
                try:
                    query = re.findall(p1, action)[0]
                except:
                    query = action.split('Query[', 1)[1]
                answer = self.QA_module.predict(query, ob_history, entry['evidence'] if self.gold else None)
                ob_history += f'{answer}\n'
                if answer['answer_text'].strip() == "":
                    answer['answer_text'] = 'unanswerable'
                step_str = f"Action {i}: Query[{query}]\nObservation {i}: [{answer['answer_text']}]\n"
                tmp_prompt += step_str
            elif action.startswith('Verify['):
                p1 = re.compile(f'Verify\[(.*)]', re.S)
                try:
                    claim = re.findall(p1, action)[0]
                except:
                    claim = action.split('Verify[', 1)[1]
                answer = self.QA_module.verify(claim, ob_history, entry['evidence'] if self.gold else None)
                ob_history += f'{answer}\n'
                if answer['answer_text'].strip() == "":
                    answer['answer_text'] = 'True'
                step_str = f"Action {i}: Verify[{claim}]\nObservation {i}: [{answer['answer_text']}]\n"
                tmp_prompt += step_str
            elif action.startswith('End['):
                p1 = re.compile(f'End\[(.*)]', re.S)
                try:
                    label = re.findall(p1, action)[0]
                    save['prediction'] = label.strip().split('\n')[0]
                except:
                    label = 'none'
                    save['prediction'] = 'none'
                if 'true' in label.lower():
                    print('error True')
                    label = 'supports'
                elif 'false' in label.lower():
                    print('error False')
                    label = 'refutes'
                step_str = f"Action {i}: End[{label}]"
                tmp_prompt += step_str
                break
            else:
                step_str = f"Action {i}: {action}"
                tmp_prompt += step_str
                save['prediction'] = 'none'
                break

            if self.transfer:
                if self.general:
                    transfer = self.model.generate(full_prompts=tmp_prompt + f"Transfer {i}: "
                                                        , max_new_tokens=self.max_new_tokens
                                                        , enable_lora=True if self.peft_model else False
                                                        , stops=[f'\n']).strip()
                else:
                    transfer = self.model.chat_generate(full_prompts=tmp_prompt + f"Transfer {i}: "
                                                        , max_new_tokens=self.max_new_tokens
                                                        , enable_lora=True if self.peft_model else False
                                                        , stops=[f'\n']).strip()
                # 格式设置
                transfer = transfer.strip()
                if not transfer.startswith('['):
                    transfer = '[' + transfer
                if not transfer.endswith(']'):
                    transfer = transfer + ']'

                tmp_prompt += f'Transfer {i}: {transfer}\n'

            if i == 9:
                save['prediction'] = 'none'
                step_str = f"Action {i}: {action}"
                tmp_prompt += step_str
                break

        output = tmp_prompt.split(prompt, 1)[1]
        tmp_claim = prompt.strip().split('\n')[-1]
        save['rationale'] = tmp_claim + '\n' + output
        return save

    def single_inference(self, entry):
        entry['full_prompt'] = self.prompt_loader.iter_prompt_construction(entry['claim'], "UNKNOWN", self.dataset_name)
        print(self.single_iterative_qa(entry))


def parse_args():
    parser = argparse.ArgumentParser()
    # dataset args
    parser.add_argument('--dataset_name', default=None, type=str)
    parser.add_argument('--data_path', type=str, required=True)
    parser.add_argument('--num_eval_samples', default=-1, type=int)
    parser.add_argument('--num_vote', default=1, type=int)
    parser.add_argument('--save_path', default='./results/iter', type=str)
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--split', type=str, default=None)
    parser.add_argument('--model_name', type=str, default='Llama3-8b')
    parser.add_argument('--max_new_tokens', type=int, default=200)
    parser.add_argument('--quantization', type=str, default=None)
    parser.add_argument('--given_full_path', type=str, default=None)

    parser.add_argument('--qa_model', type=str, default=None)
    parser.add_argument('--num_retrieved', default=5, type=int)
    parser.add_argument('--max_evidence_length', default=4096, type=int)

    parser.add_argument('--seed', type=int, default=233)

    parser.add_argument('--do_sample', action='store_true')
    parser.add_argument('--vllm', action='store_true')
    parser.add_argument('--old', action='store_true')
    parser.add_argument('--gold', action='store_true')
    parser.add_argument('--general', action='store_true')
    parser.add_argument('--no_transfer', action='store_true')

    parser.add_argument('--iter_prompts_version', type=int, required=True)
    parser.add_argument('--rewrite_prompts_version', type=int, required=True)
    parser.add_argument('--save_tag', type=str, required=True)

    parser.add_argument('--peft_model', type=str, default=None)
    parser.add_argument('--api_key', type=str, default='sk-664878c9c031401fa413851d9354dd7c')
    parser.add_argument('--url', type=str, default='https://api.deepseek.com')
    parser.add_argument('--model_type', type=str, default='deepseek-coder')
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print(args)
    model = IterationQuery()
    model.batch_inference(batch_size=args.batch_size)

"""
CUDA_VISIBLE_DEVICES=2 python ./src/Iteration_query.py \
                    --data_path ./FC_datasets \
                    --split test \
                    --dataset_name HOVER \
                    --num_eval_samples -1 \
                    --num_vote 1 \
                    --seed -1 \
                    --model_name Llama3.1-8b \
                    --iter_prompts_version 10 \
                    --rewrite_prompts_version -1 \
                    --save_tag d10 \
                    --save_path ./results/iter/ \
                    --vllm \
                    --general \
                    --qa_model deepseek
                    
CUDA_VISIBLE_DEVICES=0,3 python ./src/Iteration_query.py \
                    --data_path ./FC_datasets \
                    --split dev \
                    --dataset_name FEVEROUS \
                    --num_eval_samples -1 \
                    --num_vote 1 \
                    --seed -1 \
                    --model_name Llama3.1-8b \
                    --iter_prompts_version 10 \
                    --rewrite_prompts_version -1 \
                    --save_tag Tn10 \
                    --save_path ./results/iter/ \
                    --vllm \
                    --general \
                    --no_transfer \
                    --qa_model ../pretrained_model/google-flan-t5-xl

CUDA_VISIBLE_DEVICES=7,1 python ./src/Iteration_query.py \
                    --data_path ./FC_datasets \
                    --split dev \
                    --dataset_name HOVER \
                    --num_eval_samples -1 \
                    --num_vote 1 \
                    --seed -1 \
                    --model_name Llama3.1-8b \
                    --iter_prompts_version 10 \
                    --rewrite_prompts_version -1 \
                    --save_tag T10 \
                    --save_path ./results/iter/ \
                    --vllm \
                    --general \
                    --qa_model ../pretrained_model/google-flan-t5-xl

CUDA_VISIBLE_DEVICES=2 python ./src/Iteration_query.py \
        --data_path ./FC_datasets \
        --split test \
        --dataset_name HOVER \
        --num_eval_samples -1 \
        --num_vote 1 \
        --seed -1 \
        --model_name Llama3.1-8b \
        --iter_prompts_version 0 \
        --rewrite_prompts_version -1 \
        --save_tag D5_deepseek \
        --vllm \
        --save_path ./results/iter/STaR-11 \
        --qa_model deepseek \
        --peft_model ./results/iter/STaR-11/finetune_models/HOVER_N=4000_Llama3.1-8b_iter5_deepseek
        
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=./ python ./src/Iteration_query.py \
                    --data_path ./FC_datasets \
                    --split test \
                    --dataset_name HOVER \
                    --num_eval_samples -1 \
                    --num_vote 1 \
                    --seed -1 \
                    --model_name Llama3.2-1b \
                    --iter_prompts_version 10 \
                    --rewrite_prompts_version -1 \
                    --save_tag 10 \
                    --save_path ./results/iter \
                    --vllm \
                    --general \
                    --qa_model deepseek 
"""
