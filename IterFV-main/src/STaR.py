import argparse
import json
import os
import random
import re


class STaR:
    def __init__(self, args):
        self.start_iter = args.start_iter
        self.n_iters = args.n_iters
        self.skip_sub = args.skip_sub
        self.base_epochs = args.base_epochs
        self.add_epochs = args.add_epochs
        self.deepseek = args.deepseek
        self.T5 = args.T5

        self.device = args.device
        self.model_name = args.model_name
        self.dataset_name = args.dataset_name
        self.num_vote = args.num_vote

        self.iter_prompts_version = args.iter_prompts_version
        self.rationalization = args.rationalization
        self.rationalization_iter_prompts_version = args.rationalization_iter_prompts_version
        self.rewrite_prompts_version = args.rewrite_prompts_version
        self.seed = args.seed
        self.eval_seed = args.eval_seed
        self.gen_num = args.gen_num
        self.eval_num = args.eval_num
        self.save_path = args.save_path

        self.train_dataset_name = args.train_dataset_name
        self.train_learning_rate = args.train_learning_rate
        self.per_device_train_batch_size = args.per_device_train_batch_size
        self.per_device_eval_batch_size = args.per_device_eval_batch_size
        self.gradient_accumulation_steps = args.gradient_accumulation_steps
        self.torch_dtype = args.torch_dtype
        self.warmup_ratio = args.warmup_ratio
        self.output_dir = args.output_dir

        self.api_key = args.api_key
        self.url = args.url
        self.filter_model = args.filter_model
        self.no_filter = args.no_filter

        if self.rationalization:
            try:
                with open(f'{self.save_path}/{self.dataset_name}_cache_{self.start_iter - 1}.json', 'r') as f:
                    data = json.load(f)
                self.cache = {}
                for entry in data:
                    self.cache[entry['id']] = entry
            except FileNotFoundError:
                self.cache = {}
            # print(self.cache)

    def re_generate_rationale(self, cur_iter, data):
        deep_seek_tag = '_deepseek' if self.deepseek else ''

        cache_data = [self.cache[en['id']] for en in data if en['id'] in self.cache.keys()]
        re_data = [en for en in data if en['id'] not in self.cache.keys()]

        save_path = f'{self.save_path}/{self.dataset_name}_V={self.num_vote}_N={self.gen_num}_{self.model_name}_vT{cur_iter}{deep_seek_tag}_rationale.json'
        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump(re_data, f, indent=2)
        cmd_str = f'''
                        CUDA_VISIBLE_DEVICES={self.device} python ./src/Iteration_query.py \
                            --data_path ./FC_datasets \
                            --split train \
                            --dataset_name {self.dataset_name} \
                            --model_name deepseek \
                            --num_eval_samples -1 \
                            --num_vote {self.num_vote} \
                            --seed -1 \
                            --iter_prompts_version {self.rationalization_iter_prompts_version} \
                            --rewrite_prompts_version {self.rewrite_prompts_version} \
                            --save_tag T{cur_iter}{deep_seek_tag}_rationale \
                            --save_path {self.save_path} \
                            --gold \
                            --given_full_path {save_path}
                        '''
        code = os.system(cmd_str)
        if code != 0:
            raise Exception(f"在第{cur_iter}轮rationale时错误，错误代码为{code}")
        with open(os.path.join(self.save_path
                ,
                               f'{self.dataset_name}_V={self.num_vote}_N=-1_deepseek_iteration_train_vT{cur_iter}{deep_seek_tag}_rationale.json')
                , 'r', encoding='utf-8') as f:
            new_data = json.load(f)
        data_to_be_filter = cache_data
        for i in range(len(new_data)):
            self.cache[new_data[i]['id']] = new_data[i]
            if 'prediction' in new_data[i].keys() and new_data[i]['gold'] == new_data[i]['prediction']:
                data_to_be_filter.append(new_data[i])
        with open(f'{self.save_path}/{self.dataset_name}_cache_{self.start_iter}.json', 'w', encoding='utf-8') as f:
            tmp_data = []
            for key, val in self.cache.items():
                tmp_data.append(val)
            json.dump(tmp_data, f, indent=2)
        return data_to_be_filter

    def filter_correct(self, cur_iter):
        deep_seek_tag = '_deepseek' if self.deepseek else ''
        with open(os.path.join(self.save_path
                ,
                               f'{self.dataset_name}_V={self.num_vote}_N={self.gen_num}_{self.model_name}_iteration_train_vT{cur_iter}{deep_seek_tag}.json')
                , 'r', encoding='utf-8') as f:
            data = json.load(f)
        data_to_be_filter = []
        for i in range(len(data)):
            if 'prediction' in data[i].keys() and data[i]['gold'] == data[i]['prediction']:
                data_to_be_filter.append(data[i])

        if self.rationalization:
            data_to_be_rationale = []
            for i in range(len(data)):
                if 'prediction' not in data[i].keys() or data[i]['gold'] != data[i]['prediction']:
                    data_to_be_rationale.append(data[i])
            data_to_be_rationale = self.re_generate_rationale(cur_iter, data_to_be_rationale)
            data_to_be_filter.extend(data_to_be_rationale)
        with open(os.path.join(self.save_path
                ,
                               f'{self.dataset_name}_V={self.num_vote}_N={self.gen_num}_{self.model_name}_vT{cur_iter}{deep_seek_tag}_tmp.json')
                , 'w', encoding='utf-8') as f:
            json.dump(data_to_be_filter, f, indent=2)

    def train_data_format(self, datas):
        instruction = f'''You are a decision-making agent verifying a given claim. 
    You should collect the data to verify a given claim: 
    Query: Useful for when you need to collect the information to anaphora resolution. Query cannot contain pronouns.
    Verify: Useful to verify the part of the claim. The sub-claim to be verify must be one-hop.
    End: The verification process can only be ended when Transfer is True or False or common sense
    Transfer {{i}}: Use the Observation information to simplify the claim.'''

        res = []
        for cat in ['supports', 'refutes']:
            for entry in datas[cat]:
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
        return res

    def filter_good(self, cur_iter):
        deep_seek_tag = '_deepseek' if self.deepseek else ""

        suffix = 'tmp' if self.no_filter else 'filter' # 是否filter

        data_to_train = []
        id2position = {}
        for i in range(1, cur_iter + 1):
            with open(os.path.join(self.save_path
                    ,
                                   f'{self.dataset_name}_V={self.num_vote}_N={self.gen_num}_{self.model_name}_vT{i}{deep_seek_tag}_{suffix}.json')
                    , 'r', encoding='utf-8') as f:
                data = json.load(f)
            for j in range(len(data)):
                idx = data[j]['id']
                if idx in id2position:
                    position = id2position[idx]
                    data_to_train[position] = data[j]
                else:
                    id2position[idx] = len(data_to_train)
                    data_to_train.append(data[j])
        data_with_type = {
            'supports': []
            , 'refutes': []
        }

        if not self.no_filter:
            for entry in data_to_train:
                if 'good' in entry['evaluation']:
                    data_with_type[entry['gold']].append(entry)

        print(len(data_with_type['supports']), len(data_with_type['refutes']))
        min_num = min(len(data_with_type['supports']), len(data_with_type['refutes']))
        data_with_type['supports'] = random.sample(data_with_type['supports'], min_num)
        data_with_type['refutes'] = random.sample(data_with_type['refutes'], min_num)
        data_to_train = self.train_data_format(data_with_type)
        save_filename = os.path.join(self.save_path
                                     ,
                                     f'{self.dataset_name}_V={self.num_vote}_N={self.gen_num}_{self.model_name}_vT{cur_iter}{deep_seek_tag}_train.json')

        with open(save_filename, 'w', encoding='utf-8') as f:
            json.dump(data_to_train, f, indent=2)

        with open(f'./data/{self.train_dataset_name}.json', 'w', encoding='utf-8') as f:
            json.dump(data_to_train, f, indent=2)

    def llm_evaluate(self, cur_iter):
        deep_seek_tag = '_deepseek' if self.deepseek else ""
        filename = os.path.join(self.save_path
                                ,
                                f'{self.dataset_name}_V={self.num_vote}_N={self.gen_num}_{self.model_name}_vT{cur_iter}{deep_seek_tag}_tmp.json')
        save_filename = os.path.join(self.save_path
                                     ,
                                     f'{self.dataset_name}_V={self.num_vote}_N={self.gen_num}_{self.model_name}_vT{cur_iter}{deep_seek_tag}_filter.json')
        code = os.system(f'''
                        python src/{self.dataset_name}_filter.py \
                            --file_path {filename} \
                            --save_path {save_filename} \
                            --api_key {self.api_key} \
                            --url {self.url} \
                            --model {self.filter_model} \
                            --dataset_text_field rationale 
            ''')
        if code != 0:
            raise Exception(f"在第{cur_iter}轮过滤时错误，错误代码为{code}")

    def process_train_data(self, cur_iter):
        self.filter_correct(cur_iter)
        if not self.no_filter:
            self.llm_evaluate(cur_iter)
        self.filter_good(cur_iter)

    def gen_train(self, cur_iter):
        print('gen_train!!!')
        deep_seek_tag = '_deepseek' if self.deepseek else ""
        cmd_str = f'''
                CUDA_VISIBLE_DEVICES={self.device} python ./src/Iteration_query.py \
                    --data_path ./FC_datasets \
                    --split train \
                    --dataset_name {self.dataset_name} \
                    --num_eval_samples {self.gen_num} \
                    --num_vote {self.num_vote} \
                    --seed {random.randint(100, 10000)} \
                    --model_name {self.model_name} \
                    --iter_prompts_version {self.iter_prompts_version if cur_iter == 1 else 0} \
                    --rewrite_prompts_version {self.rewrite_prompts_version} \
                    --save_tag T{cur_iter}{deep_seek_tag} \
                    --save_path {self.save_path} \
                    --do_sample \
                    --vllm \
                    --api_key {self.api_key} \
                    --url {self.url} \
                    --model_type {self.filter_model} \
                '''
        if cur_iter > 1:
            peft_model_path = os.path.join(self.output_dir,
                                           f'{self.dataset_name}_N={self.gen_num}_{self.model_name}_iter{cur_iter - 1}{deep_seek_tag}')
            cmd_str += f" --peft_model {peft_model_path}"
        if self.deepseek:
            cmd_str += f' --qa_model deepseek'
        elif self.T5:
            cmd_str += f' --qa_model ../pretrained_model/google-flan-t5-xl'

        if cur_iter == 1:
            cmd_str += f' --general'
        code = os.system(cmd_str)
        print(code)
        if code != 0:
            raise Exception(f"在第{cur_iter}轮生成数据时错误，错误代码为{code}")

    def get_model_path(self, model_name):
        if model_name == 'Llama3-8b':
            return '../pretrained_model/Meta-Llama-3-8B-Instruct'
        elif model_name == 'Llama3.2-3b':
            return '../pretrained_model/Meta-Llama-3.2-3B-Instruct'
        elif model_name == 'Llama3.2-1b':
            return '../pretrained_model/Meta-Llama-3.2-1B-Instruct'
        elif model_name == 'Qwen2-7B':
            return '../pretrained_model/Qwen-Qwen2-7B-Instruct'
        elif model_name == 'glm4-9B':
            return '../pretrained_model/glm-4-9b-chat'
        elif model_name == 'Llama3.1-8b':
            return '../pretrained_model/Meta-Llama-3.1-8B-Instruct'
        else:
            raise ValueError("模型不存在")

    # 注意llama之外的模型
    def train_model(self, cur_iter):
        print('train model!!!')
        deep_seek_tag = '_deepseek' if self.deepseek else ""
        model_path = self.get_model_path(self.model_name)
        output_path = os.path.join(self.output_dir,
                                   f'{self.dataset_name}_N={self.gen_num}_{self.model_name}_iter{cur_iter}{deep_seek_tag}')
        epochs = self.base_epochs + (cur_iter - 1) * self.add_epochs
        device = self.device[0]
        code = os.system(f'''
            CUDA_VISIBLE_DEVICES={device} llamafactory-cli train  \
                --model_name_or_path {model_path} \
                --stage sft \
                --do_train true \
                --finetuning_type lora \
                --lora_target all \
                --dataset {self.train_dataset_name} \
                --template llama3\
                --cutoff_len 1024 \
                --max_samples 1000 \
                --overwrite_cache true \
                --preprocessing_num_workers 16 \
                --output_dir {output_path} \
                --logging_steps 10 \
                --save_steps 500 \
                --plot_loss true \
                --overwrite_output_dir true \
                --per_device_train_batch_size {self.per_device_train_batch_size} \
                --gradient_accumulation_steps {self.gradient_accumulation_steps} \
                --learning_rate {self.train_learning_rate} \
                --num_train_epochs {epochs} \
                --lr_scheduler_type cosine \
                --warmup_ratio {self.warmup_ratio} \
                --bf16 true \
                --ddp_timeout 180000000\
                --val_size 0.1 \
                --per_device_eval_batch_size {self.per_device_eval_batch_size} \
                --eval_strategy steps \
                --eval_steps 500
        ''')
        print(code)
        if code != 0:
            raise Exception(f"在第{cur_iter}轮训练时错误，错误代码为{code}")

    def eval_model(self, cur_iter):
        print('eval!!!')
        deep_seek_tag = '_deepseek' if self.deepseek else ""
        peft_model_path = os.path.join(self.output_dir,
                                       f'{self.dataset_name}_N={self.gen_num}_{self.model_name}_iter{cur_iter}{deep_seek_tag}')
        deep_seek_tag = '_deepseek' if self.deepseek else ""
        cmd_str = f'''
                    CUDA_VISIBLE_DEVICES={self.device} python ./src/Iteration_query.py \
                        --data_path ./FC_datasets \
                        --split test \
                        --dataset_name {self.dataset_name} \
                        --num_eval_samples {self.eval_num} \
                        --num_vote {self.num_vote} \
                        --seed {self.eval_seed} \
                        --model_name {self.model_name} \
                        --iter_prompts_version 0 \
                        --rewrite_prompts_version {self.rewrite_prompts_version} \
                        --save_tag D{cur_iter}{deep_seek_tag} \
                        --save_path {self.save_path} \
                        --vllm \
                        --peft_model {peft_model_path} \
                        --api_key {self.api_key} \
                        --url {self.url} \
                        --model_type {self.filter_model} \
                '''
        if self.deepseek:
            cmd_str += f'--qa_model deepseek'
        if self.T5:
            cmd_str += f' --qa_model ../pretrained_model/google-flan-t5-xl'
        code = os.system(cmd_str)
        print(code)
        if code != 0:
            raise Exception(f"在第{cur_iter}轮评判时错误，错误代码为{code}")

    def star(self):
        random.seed(self.seed)
        for cur_iter in range(self.start_iter, self.n_iters + 1):
            if self.skip_sub < 1:
                self.gen_train(cur_iter)  # Generate the training set
            if self.skip_sub < 2:
                self.process_train_data(cur_iter)  # Process the data
            if self.skip_sub < 3:
                self.train_model(cur_iter)  # Train the new model
            if self.skip_sub < 4:
                self.eval_model(cur_iter)  # Evaluate the new model
            self.skip_sub = -1


def get_parser():
    parser = argparse.ArgumentParser(description='iter')
    # STaR argument
    parser.add_argument('--start_iter', type=int, default=1)
    parser.add_argument('--n_iters', type=int, default=10)
    parser.add_argument('--skip_sub', type=int, default=0)
    parser.add_argument("--base_epochs", type=float, default=3., help="Epochs for the first iteration")
    parser.add_argument("--add_epochs", type=float, default=0, help="Epochs to add each iteration")
    parser.add_argument("--deepseek", action='store_true')
    parser.add_argument("--T5", action='store_true')
    parser.add_argument("--no_filter", action='store_true')

    # model or datasets argument
    parser.add_argument('--device', type=str, required=True)
    parser.add_argument('--model_name', type=str, required=True)
    parser.add_argument('--dataset_name', type=str, required=True)
    parser.add_argument('--num_vote', type=int, default=1)

    # gen train argument
    parser.add_argument('--iter_prompts_version', type=int, required=True)
    parser.add_argument('--rationalization', action='store_true')
    parser.add_argument('--rationalization_iter_prompts_version', type=int, default=-1)
    parser.add_argument('--rewrite_prompts_version', type=int, default=-1)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--eval_seed', type=int, default=11)
    parser.add_argument('--gen_num', type=int, required=True)
    parser.add_argument('--eval_num', type=int, required=True)
    parser.add_argument('--save_path', type=str, required=True)

    # train argument
    parser.add_argument("--train_dataset_name", type=str, required=True)
    parser.add_argument('--train_learning_rate', type=float, default=1e-4)
    parser.add_argument('--per_device_train_batch_size', type=int, default=2)
    parser.add_argument('--per_device_eval_batch_size', type=int, default=2)
    parser.add_argument('--gradient_accumulation_steps', type=int, default=4)
    parser.add_argument('--torch_dtype', type=str, default='bfloat16')
    parser.add_argument('--warmup_ratio', type=int, default=0.1)
    parser.add_argument('--output_dir', type=str, required=True)

    # filter argument
    parser.add_argument('--api_key', type=str, default='sk-8237e5857be7443bb4e5a08fe9104d63')
    parser.add_argument('--url', type=str, default='https://api.deepseek.com')
    # parser.add_argument('--filter_api_key', type=str, default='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')
    # parser.add_argument('--filter_url', type=str, default='')

    parser.add_argument('--filter_model', type=str, default='deepseek-coder')
    return parser


if __name__ == "__main__":
    star = STaR(get_parser().parse_args())
    star.star()
'''要有第一轮的filter，如果QRC，要加第一轮的HOVER_cache。这都是第一轮蒸馏中生成的4000条
python ./src/STaR.py  \
    --device 0,1    \
    --start_iter 1   \
    --skip_sub 0     \
    --n_iters 6    \
    --save_path ./results/iter/STaR-12  \
    --output_dir ./results/iter/STaR-12/finetune_models   \
    --model_name Llama3.1-8b \
    --dataset_name FEVEROUS  \
    --iter_prompts_version 10  \
    --rewrite_prompts_version -1  \
    --gen_num 4000  \
    --eval_num -1 \
    --T5 \
    --train_dataset_name diy_deepseek 

PYTHONPATH=./ python ./src/STaR.py  \
    --device 0    \
    --start_iter 1   \
    --skip_sub 3     \
    --n_iters 1    \
    --save_path ./results/iter/rebuttal_31  \
    --output_dir ./results/iter/rebuttal_31/finetune_models   \
    --model_name Llama3.2-3b \
    --dataset_name HOVER  \
    --iter_prompts_version 0  \
    --rewrite_prompts_version -1  \
    --gen_num 4000  \
    --eval_num -1 \
    --deepseek \
    --train_dataset_name diy3_deepseek 

PYTHONPATH=./ python ./src/STaR.py  \
    --device 2    \
    --start_iter 4   \
    --skip_sub 0     \
    --n_iters 6    \
    --save_path ./results/iter/rebuttal_33  \
    --output_dir ./results/iter/rebuttal_33/finetune_models   \
    --model_name Llama3.2-1b \
    --dataset_name HOVER  \
    --iter_prompts_version 0  \
    --rewrite_prompts_version -1  \
    --gen_num 4000  \
    --eval_num -1 \
    --deepseek \
    --train_dataset_name diy_deepseek 
    
PYTHONPATH=./ python ./src/STaR.py  \
    --device 1    \
    --start_iter 2   \
    --skip_sub 1     \
    --n_iters 6    \
    --save_path ./results/iter/rebuttal_32  \
    --output_dir ./results/iter/rebuttal_32/finetune_models   \
    --model_name Llama3.2-3b \
    --dataset_name HOVER  \
    --iter_prompts_version 0  \
    --rewrite_prompts_version -1  \
    --gen_num 4000  \
    --eval_num -1 \
    --deepseek \
    --rationalization \
    --rationalization_iter_prompts_version 10 \
    --train_dataset_name diy2_deepseek 
    
PYTHONPATH=./ python ./src/STaR.py  \
    --device 0    \
    --start_iter 3   \
    --skip_sub 0     \
    --n_iters 6   \
    --save_path ./results/iter/rebuttal_34  \
    --output_dir ./results/iter/rebuttal_34/finetune_models   \
    --model_name Llama3.2-1b \
    --dataset_name HOVER  \
    --iter_prompts_version 0  \
    --rewrite_prompts_version -1  \
    --gen_num 4000  \
    --eval_num -1 \
    --deepseek \
    --rationalization \
    --rationalization_iter_prompts_version 10 \
    --train_dataset_name diy3_deepseek 
'''
