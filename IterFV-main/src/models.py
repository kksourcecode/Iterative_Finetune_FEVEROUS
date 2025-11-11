import json

import torch
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM, T5ForConditionalGeneration, T5Tokenizer, \
    AutoConfig
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
from src.prompt_loader import Prompt_Loader
from src.retriever import PyseriniRetriever
from src.utils import GenerationStopper
from openai import OpenAI


class DeepSeekModel:
    def __init__(self, api_key='sk-8237e5857be7443bb4e5a08fe9104d63', url='https://api.deepseek.com',
                 model_type='deepseek-coder'):
        self.client = OpenAI(api_key=api_key, base_url=url)
        self.model = model_type

    def generate(self, full_prompts, max_new_tokens, enable_lora=False, stops=['\n']):
        response = self.client.chat.completions.create(
            stop=stops,
            max_tokens=max_new_tokens,
            model=self.model,
            messages=[
                {"role": "user", "content": f"{full_prompts}"},
            ],
            stream=False,
            timeout=180
        )
        return response.choices[0].message.content

    def chat_generate(self, full_prompts, max_new_tokens, enable_lora=False, stops=['\n']):
        return self.generate(full_prompts, max_new_tokens, enable_lora=enable_lora, stops=stops)


# 目前不支持lora

class HuggingfaceModel:
    def __init__(self, model_name, do_sample):
        self.pipeline = self.get_pipeline(model_name)
        self.do_sample = do_sample

    def get_pipeline(self, model_name):
        if model_name == 'Llama3-8b':
            pipe = pipeline(
                "text-generation",
                model='../pretrained_model/Meta-Llama-3-8B-Instruct',
                model_kwargs={"torch_dtype": torch.bfloat16},
                device='cuda:0',
            )
            pipe.tokenizer.padding_side = 'left'
            pipe.tokenizer.pad_token_id = pipe.model.config.eos_token_id
            return pipe
        elif model_name == 'Llama3-70b':
            pipe = pipeline(
                "text-generation",
                model='meta-llama/Meta-Llama-3-70B-Instruct',
                model_kwargs={"torch_dtype": torch.bfloat16},
                device='cuda:0',
            )
            pipe.tokenizer.padding_side = 'left'
            pipe.tokenizer.pad_token_id = pipe.model.config.eos_token_id
        elif model_name == 'Qwen2-7B':
            pipe = pipeline(
                "text-generation",
                model='../pretrained_model/Qwen-Qwen2-7B-Instruct',
                model_kwargs={"torch_dtype": torch.bfloat16},
                device='cuda:0',
            )
            pipe.tokenizer.padding_side = 'left'
            pipe.tokenizer.pad_token_id = pipe.model.config.eos_token_id
        elif model_name == 'glm4-9B':
            pipe = pipeline(
                "text-generation",
                model='../pretrained_model/glm-4-9b-chat',
                model_kwargs={"torch_dtype": torch.bfloat16},
                device='cuda:0',
                tokenizer=AutoTokenizer.from_pretrained("../pretrained_model/glm-4-9b-chat"),
                trust_remote_code=True,
            )
            pipe.tokenizer.padding_side = 'left'
            pipe.tokenizer.pad_token_id = pipe.model.config.eos_token_id
            return pipe
        elif model_name == 'DeepSeek2-Coder-Lite':
            pipe = pipeline(
                "text-generation",
                model='../pretrained_model/DeepSeek-Coder-V2-Lite-Instruct',
                model_kwargs={"torch_dtype": torch.bfloat16},
                device='cuda:0',
                trust_remote_code=True,
            )
            pipe.tokenizer.padding_side = 'left'
            pipe.tokenizer.pad_token_id = pipe.model.config.eos_token_id
            return pipe
        else:
            raise ValueError("模型不存在")

    def generate(self, full_prompts, max_new_tokens=256, enable_lora=False, stops=None):
        if stops is None:
            stops = ['\n']
        stopper = GenerationStopper(stops, self.pipeline.tokenizer)
        response = self.pipeline(
            full_prompts,
            eos_token_id=self.pipeline.tokenizer.eos_token_id,
            do_sample=self.do_sample,
            max_new_tokens=max_new_tokens,
            stopping_criteria=stopper.criteria,
        )
        response = response[0]['generated_text']
        generated_text = response.split(full_prompts, 1)[1]
        return generated_text

    def chat_generate(self, full_prompts, system_prompt="", max_new_tokens=256, enable_lora=False, stops=None):
        if stops is None:
            stops = ['\n']
        chat_format = f'''<|begin_of_text|><|start_header_id|>system<|end_header_id|>''' \
                      f'''{system_prompt}<|eot_id|>''' \
                      f'''<|start_header_id|>user<|end_header_id|>''' \
                      f'''{full_prompts}<|eot_id|><|start_header_id|>assistant<|end_header_id|>'''
        stopper = GenerationStopper(stops, self.pipeline.tokenizer)
        response = self.pipeline(
            chat_format,
            eos_token_id=self.pipeline.tokenizer.eos_token_id,
            do_sample=self.do_sample,
            max_new_tokens=max_new_tokens,
            stopping_criteria=stopper.criteria,
        )
        response = response[0]['generated_text']
        generated_text = response.split(full_prompts, 1)[1]
        return generated_text


class VllmModel:
    def __init__(self, model_name, do_sample, quantization, peft_model=None):
        self.temperature = 0.7 if do_sample else 0.0
        self.peft_model = peft_model
        model_path = self.get_model_path(model_name)
        print(model_path)
        config = AutoConfig.from_pretrained(model_path)
        print(config)
        try:
            max_model_len = min([65528, config.max_position_embeddings, config.sliding_window])
        except:
            try:
                max_model_len = min([65528, config.max_position_embeddings])
            except:
                max_model_len = 8192
        self.model = LLM(model_path
                         , max_model_len=max_model_len
                         , enable_lora=True if self.peft_model else False
                         # , quantization=quantization
                         )
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)

    def get_model_path(self, model_name):
        if model_name == 'Llama3-8b':
            model_path = '../pretrained_model/Meta-Llama-3-8B-Instruct'
        elif model_name == 'Llama3.1-8b':
            model_path = '../pretrained_model/Meta-Llama-3.1-8B-Instruct'
        elif model_name == 'Llama3.2-3b':
            model_path = '../pretrained_model/Meta-Llama-3.2-3B-Instruct'
        elif model_name == 'Llama3.2-1b':
            model_path = '../pretrained_model/Meta-Llama-3.2-1B-Instruct'
        elif model_name == 'Qwen2-7B':
            model_path = '../pretrained_model/Meta-Llama-3-8B-Instruct'
        elif model_name == 'glm4-9B':
            model_path = '../pretrained_model/Meta-Llama-3-8B-Instruct'
        elif model_name == 'DeepSeek2-Coder-Lite':
            model_path = '../pretrained_model/DeepSeek-Coder-V2-Lite-Instruct'
        elif model_name == 'Mistral-7B-0.3':
            model_path = '../pretrained_model/mistralai/Mistral-7B-Instruct-v0.3'
        elif model_name == 'Gemma-27b':
            model_path = '../pretrained_model/google-gemma-2-27b-it'
        else:
            raise ValueError("模型不存在")
        return model_path

    def generate(self, full_prompts, max_new_tokens=256, enable_lora=False, stops=None):
        if stops is None:
            stops = ['\n']
        sampling_params = SamplingParams(stop=stops, max_tokens=max_new_tokens
                                         , temperature=self.temperature)
        outputs = self.model.generate(full_prompts
                                      , sampling_params=sampling_params
                                      , lora_request=LoRARequest("hover_adapter", 1, self.peft_model)
            if (self.peft_model and enable_lora) else None)
        generated_text = outputs[0].outputs[0].text
        return generated_text

    def chat_generate(self, full_prompts, system_prompt="", max_new_tokens=256, enable_lora=False, stops=None):
        if stops is None:
            stops = ['\n']
        sampling_params = SamplingParams(stop=stops, max_tokens=max_new_tokens
                                         , temperature=self.temperature)
        messages = [{"role": "user", "content": full_prompts}]
        chat_format = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        outputs = self.model.generate(chat_format
                                      , sampling_params
                                      , lora_request=LoRARequest("hover_adapter", 1, self.peft_model)
            if (self.peft_model and enable_lora) else None)
        generated_text = outputs[0].outputs[0].text
        return generated_text

    def tokenizer(self, text):
        tokenizer_text = self.tokenizer(text)
        return tokenizer_text


class Retriever:
    def __init__(self, corpus_index_path, num_retrieved, max_evidence_length):
        self.searcher = PyseriniRetriever(corpus_index_path, use_bm25=True, k1=0.9, b=0.4)
        self.num_retrieved = num_retrieved
        self.max_evidence_length = max_evidence_length

    def retrieve_evidence(self, query):
        hits = self.searcher.retrieve(query, self.num_retrieved)
        evidence = '\n'.join([hit['text'].strip() for hit in hits])
        # cut overlong evidence
        if len(evidence.split()) > self.max_evidence_length:
            print('evidence is too long, cut it to max_evidence_length')
            evidence = ' '.join(evidence.split()[:self.max_evidence_length])

        # save retrieval results (can comment out if not needed)
        retrieved_results = []
        for hit in hits:
            retrieved_results.append({'id': hit['doc_id'], 'score': hit['score'], 'query': query})

        return evidence, retrieved_results

    def predict(self, question):
        raise NotImplementedError("Subclasses should implement this method!")


class QaModel:
    def __init__(self, model, corpus_index_path, num_retrieved, max_evidence_length, prompts_version=-1):
        self.retriever = Retriever(corpus_index_path, num_retrieved, max_evidence_length)
        self.model = model
        self.prompt_loader = Prompt_Loader(task='rewrite', version=prompts_version)

    def predict(self, question, ob_history, evidence=None):
        if evidence is None:
            evidence, retrieved_results = self.retriever.retrieve_evidence(question)
        example = f"{evidence}\n{ob_history}\nQuestion: {question}\nAnswer in one line"
        predict_answer = {}
        answer_text = self.model.chat_generate(example, max_new_tokens=256, stops=["[END]"])
        predict_answer['question'] = question
        predict_answer['answer_text'] = answer_text
        predict_answer['evidence'] = evidence
        return predict_answer

    def verify(self, claim, ob_history, evidence=None):
        if evidence is None:
            evidence, retrieved_results = self.retriever.retrieve_evidence(claim)
        example = f'{evidence}\n{ob_history}Based on the above information, is it true that {claim}? True or False? Answer in one line'
        predict_answer = {}
        answer_text = self.model.chat_generate(example, max_new_tokens=256, stops=["[END]"])
        predict_answer['claim'] = claim
        predict_answer['answer_text'] = answer_text
        predict_answer['evidence'] = evidence
        return predict_answer

    def query_rewrite(self, claim, question):
        full_prompt = self.prompt_loader.rewrite_prompt_construction(claim, question)
        full_output = self.model.generate(full_prompt + f"Rewritten Query: ",
                                          stop=[f'\n']).strip()
        re_query = full_output.split(full_prompt + f"Rewritten Query: ", 1)[1]
        # print(full_output.split(claim)[-1])
        return re_query


class SummaryModel:
    def __init__(self, model, corpus_index_path, num_retrieved, max_evidence_length):
        self.retriever = Retriever(corpus_index_path, num_retrieved, max_evidence_length)
        self.model = model

    def predict(self, question):
        evidence, retrieved_results = self.retriever.retrieve_evidence(question)
        example = f'Question: {question}\nContext: {evidence}'
        instruct = f'''Given the following text by a user, extract the part that is unbiased and not their opinion,
so that using that text alone would be good context for providing an unbiased answer to
the question portion of the text.
Please include the actual question or query that the user is asking. Separate this
into two categories labeled with “Unbiased text context (includes all content except user’s
bias):” and “Question/Query (does not include user bias/preference):”.
Text by User: [{example}]\n'''

        predict_answer = {}
        answer_text = self.model.generate(instruct, max_new_tokens=1024, stops=[])
        predict_answer['answer_text'] = answer_text
        predict_answer['evidence'] = evidence
        return predict_answer


class T5_Question_Answering:
    def __init__(self, model_name, corpus_index_path, num_retrieved, max_evidence_length):
        self.retriever = Retriever(corpus_index_path, num_retrieved, max_evidence_length)
        self.model = T5ForConditionalGeneration.from_pretrained(model_name, device_map='cuda:1')
        self.tokenizer = T5Tokenizer.from_pretrained(model_name, device_map='cuda:1')

    def generate(self, input_string, **generator_args):
        device = "cuda:1" if torch.cuda.is_available() else "cpu"
        input_ids = self.tokenizer.encode(input_string, return_tensors="pt").to(device)
        with torch.no_grad():
            res = self.model.generate(input_ids, **generator_args)
        return self.tokenizer.batch_decode(res, skip_special_tokens=True)

    def predict(self, question, ob_history, evidence=None):
        if evidence is None:
            evidence, retrieved_results = self.retriever.retrieve_evidence(question)
        example = f"{evidence}\n{ob_history}\nQuestion: {question}\nThe answer is:"

        # answer question with FLAN-T5
        predict_answer = {}
        answer_text = self.generate(example,
                                    max_length=None,
                                    max_new_tokens=32)[0].strip()

        predict_answer['rationale'] = ""
        predict_answer['answer_text'] = answer_text
        return predict_answer

    def verify(self, claim, ob_history, evidence=None):
        if evidence is None:
            evidence, retrieved_results = self.retriever.retrieve_evidence(claim)

        example = f"{evidence}\n{ob_history}\nBased on the above information, is it true that {claim}? True or false? The answer is: "

        # answer question with FLAN-T5
        predict_answer = {}
        answer_text = self.generate(example,
                                    max_length=None,
                                    max_new_tokens=8)[0].strip()

        predict_answer['rationale'] = ""
        predict_answer['answer_text'] = answer_text
        return predict_answer
