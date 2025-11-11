from prompts.iter.prompts_v0 import HOVER_ITERATIVE_FC_V0, FEVEROUS_ITERATIVE_FC_V0
from prompts.iter.prompts_v1 import HOVER_ITERATIVE_FC_V1, FEVEROUS_ITERATIVE_FC_V1
from prompts.iter.prompts_v2 import HOVER_ITERATIVE_FC_V2, FEVEROUS_ITERATIVE_FC_V2
from prompts.iter.prompts_v3 import HOVER_ITERATIVE_FC_V3, FEVEROUS_ITERATIVE_FC_V3
from prompts.iter.prompts_v4 import HOVER_ITERATIVE_FC_V4, FEVEROUS_ITERATIVE_FC_V4
from prompts.iter.prompts_v5 import HOVER_ITERATIVE_FC_V5, FEVEROUS_ITERATIVE_FC_V5
from prompts.iter.prompts_v6 import HOVER_ITERATIVE_FC_V6, FEVEROUS_ITERATIVE_FC_V6
from prompts.iter.prompts_v8 import HOVER_ITERATIVE_FC_V8, FEVEROUS_ITERATIVE_FC_V8
from prompts.iter.prompts_v9 import HOVER_ITERATIVE_FC_V9, FEVEROUS_ITERATIVE_FC_V9
from prompts.iter.prompts_v10 import HOVER_ITERATIVE_FC_V10, FEVEROUS_ITERATIVE_FC_V10
from prompts.iter.prompts_v11 import HOVER_ITERATIVE_FC_V11, FEVEROUS_ITERATIVE_FC_V11
from prompts.iter.prompts_v12 import HOVER_ITERATIVE_FC_V12, FEVEROUS_ITERATIVE_FC_V12
from prompts.iter.prompts_v13 import HOVER_ITERATIVE_FC_V13, FEVEROUS_ITERATIVE_FC_V13
from prompts.iter.prompts_v14 import HOVER_ITERATIVE_FC_V14, FEVEROUS_ITERATIVE_FC_V14

from prompts.rewrite.prompts_v1 import REWRITE_V1
from prompts.rewrite.prompts_v2 import REWRITE_V2


class Prompt_Loader:
    def __init__(self, task, version=-1) -> None:
        self.hover_iterative_fc = self.feverous_iterative_fc = self.rewrite = None
        if task == 'iterative_qa':
            if version == 1:
                self.hover_iterative_fc = HOVER_ITERATIVE_FC_V1
                self.feverous_iterative_fc = FEVEROUS_ITERATIVE_FC_V1
            elif version == 2:
                self.hover_iterative_fc = HOVER_ITERATIVE_FC_V2
                self.feverous_iterative_fc = FEVEROUS_ITERATIVE_FC_V2
            elif version == 3:
                self.hover_iterative_fc = HOVER_ITERATIVE_FC_V3
                self.feverous_iterative_fc = FEVEROUS_ITERATIVE_FC_V3
            elif version == 4:
                self.hover_iterative_fc = HOVER_ITERATIVE_FC_V4
                self.feverous_iterative_fc = FEVEROUS_ITERATIVE_FC_V4
            elif version == 5:
                self.hover_iterative_fc = HOVER_ITERATIVE_FC_V5
                self.feverous_iterative_fc = FEVEROUS_ITERATIVE_FC_V5
            elif version == 6:
                self.hover_iterative_fc = HOVER_ITERATIVE_FC_V6
                self.feverous_iterative_fc = FEVEROUS_ITERATIVE_FC_V6
            elif version == 8:
                self.hover_iterative_fc = HOVER_ITERATIVE_FC_V8
                self.feverous_iterative_fc = FEVEROUS_ITERATIVE_FC_V8
            elif version == 9:
                self.hover_iterative_fc = HOVER_ITERATIVE_FC_V9
                self.feverous_iterative_fc = FEVEROUS_ITERATIVE_FC_V9
            elif version == 10:
                self.hover_iterative_fc = HOVER_ITERATIVE_FC_V10
                self.feverous_iterative_fc = FEVEROUS_ITERATIVE_FC_V10
            elif version == 11:
                self.hover_iterative_fc = HOVER_ITERATIVE_FC_V11
                self.feverous_iterative_fc = FEVEROUS_ITERATIVE_FC_V11
            elif version == 12:
                self.hover_iterative_fc = HOVER_ITERATIVE_FC_V12
                self.feverous_iterative_fc = FEVEROUS_ITERATIVE_FC_V12
            elif version == 13:
                self.hover_iterative_fc = HOVER_ITERATIVE_FC_V13
                self.feverous_iterative_fc = FEVEROUS_ITERATIVE_FC_V13
            elif version == 14:
                self.hover_iterative_fc = HOVER_ITERATIVE_FC_V14
                self.feverous_iterative_fc = FEVEROUS_ITERATIVE_FC_V14
            else:
                self.hover_iterative_fc = HOVER_ITERATIVE_FC_V0
                self.feverous_iterative_fc = FEVEROUS_ITERATIVE_FC_V0
        elif task == 'rewrite':
            if version == 1:
                self.rewrite = REWRITE_V1
            elif version == 2:
                self.rewrite = REWRITE_V2

        print(self.hover_iterative_fc)
        print(self.rewrite)

    def iter_prompt_construction(self, claim, label, dataset_name):
        template = None
        if dataset_name == 'HOVER':
            template = self.hover_iterative_fc
        elif dataset_name == 'FEVEROUS':
            template = self.feverous_iterative_fc
        else:
            raise NotImplementedError

        template = template.replace('[[LABEL]]', label)
        template = template.replace('[[CLAIM]]', claim)
        return template
    def rewrite_prompt_construction(self, claim, query):
        template = self.rewrite
        template = template.replace('[[CLAIM]]', claim)
        template = template.replace('[[QUERY]]', query)
        return template