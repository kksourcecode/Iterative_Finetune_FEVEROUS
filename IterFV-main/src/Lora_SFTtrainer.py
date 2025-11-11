import json
import os

import datasets
from trl.commands.cli_utils import init_zero_verbose, SFTScriptArguments, TrlParser

import torch

from transformers import AutoTokenizer, TrainingArguments, AutoModelForCausalLM

from trl import (
    ModelConfig,
    RichProgressCallback,
    SFTTrainer,
    get_peft_config,
    get_quantization_config,
    get_kbit_device_map,
    DataCollatorForCompletionOnlyLM,
)


def split_list(data, ratio=(5, 1)):
    total_ratio = sum(ratio)
    part_size = len(data) // total_ratio

    part_1 = data[:part_size * ratio[0]]
    part_2 = data[part_size * ratio[0]:]

    return part_1, part_2


def main():
    torch_dtype = (
        model_config.torch_dtype
        if model_config.torch_dtype in ["auto", None]
        else getattr(torch, model_config.torch_dtype)
    )
    print(torch_dtype)
    quantization_config = get_quantization_config(model_config)
    model_kwargs = dict(
        revision=model_config.model_revision,
        trust_remote_code=model_config.trust_remote_code,
        attn_implementation=model_config.attn_implementation,
        torch_dtype=torch_dtype,
        use_cache=False if training_args.gradient_checkpointing else True,
        device_map=get_kbit_device_map() if quantization_config is not None else None,
        quantization_config=quantization_config,
        config=os.path.join(model_config.model_name_or_path, 'config.json')
    )
    tokenizer = AutoTokenizer.from_pretrained(model_config.model_name_or_path)
    tokenizer.pad_token = tokenizer.eos_token

    # 处理数据集
    with open(args.dataset_name, 'r', encoding='utf-8') as f:
        data = json.load(f)
    # train_data, eval_data = split_list(data, ratio=(5, 1))
    train_dataset = datasets.Dataset.from_dict({"text": [item["text"] for item in data]})
    # eval_dataset = datasets.Dataset.from_dict({"text": [item["text"] for item in eval_data]})

    model = AutoModelForCausalLM.from_pretrained(model_config.model_name_or_path, **model_kwargs)
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=None,
        tokenizer=tokenizer,
        peft_config=get_peft_config(model_config),
        dataset_text_field='text'
    )
    trainer.train()
    trainer.save_model(training_args.output_dir)


if __name__ == '__main__':
    parser = TrlParser((SFTScriptArguments, TrainingArguments, ModelConfig))
    args, training_args, model_config = parser.parse_args_and_config()
    main()

"""
 CUDA_VISIBLE_DEVICES=1 python ./src/Lora_SFTtrainer.py \
            --model_name ../pretrained_model/Meta-Llama-3-8B-Instruct \
            --dataset_name ./results/iter/STaR-2/HOVER_V=1_N=4000_Llama3-8b_vT1_train.json \
            --use_peft \
            --learning_rate 2e-5 \
            --per_device_train_batch_size 1 \
            --per_device_eval_batch_size 1 \
            --gradient_accumulation_steps 8 \
            --lora_r 16 \
            --lora_alpha 32 \
            --num_train_epochs 1 \
            --output_dir ./results/iter/STaR-2/finetune_models/
"""