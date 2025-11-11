import random
from typing import List

import torch
from transformers import StoppingCriteria, StoppingCriteriaList


class GenerationStopper(StoppingCriteria):
    def __init__(self, stops: List[str], tokenizer):
        self.stop_token_words = stops
        self.tokenizer = tokenizer
        self.max_len = 0
        for stop in stops:
            input_ids = tokenizer(stop)['input_ids']
            self.max_len = max(self.max_len, len(input_ids))

    def __repr__(self):
        return f"Stopping words: {self.stop_token_words}"

    def __call__(
            self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs
    ) -> bool:
        sentence = self.tokenizer.decode(input_ids[0][-self.max_len:])
        for t in self.stop_token_words:
            if t in sentence:
                return True
        return False

    @property
    def criteria(self):
        return StoppingCriteriaList([self])

    def format(self, sentence: str):
        for w in self.stop_token_words:
            if w in sentence[-len(w):]:
                sentence = sentence[: -len(w)]
        return sentence


def gen_sub_dataset(dataset, num):
    supports = [en for en in dataset if en['label'] == 'supports']
    refutes = [en for en in dataset if en['label'] == 'refutes']
    res = []
    res.extend(random.sample(supports, int(num / 2)))
    res.extend(random.sample(refutes, int(num / 2)))
    print(sum(1 for _ in res if _['label'] == 'supports'))
    print(sum(1 for _ in res if _['label'] == 'refutes'))
    return res
