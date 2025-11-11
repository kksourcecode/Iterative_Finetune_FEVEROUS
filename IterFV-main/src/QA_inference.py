import argparse

from src.models import QaModel, SummaryModel, VllmModel


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--qa_model_path', type=str
                        , default='Llama3-8b')
    parser.add_argument('--corpus_index_path', type=str, default='./FC_datasets/HOVER/corpus/index')
    parser.add_argument('--num_retrieved', default=5, type=int)
    parser.add_argument('--max_evidence_length', default=512, type=int)
    args = parser.parse_args()
    return args


def get_verify_input():
    res = []
    res.append('The University of Colorado is not a private university.')
    res.append('Danny Glover starred in Angels in the Outfield.')
    res.append('Danny Glover starred in Predator 2.')
    res.append('The Eastern Market, Detroit is located in the Midwestern of the United States.')
    res.append('Danny Glover starred in Places in the Heart.')
    # res.append('Good Enough is song written by Amy Lee.')
    # res.append('The Red Balloon was Oscar nominated for Best Sound.')
    # res.append('Patrick Carpentier drives Ford Fusion in the NASCAR Sprint Cup.')
    # res.append('Ford Fusion was introduced in 2006.')
    # res.append('Fitness was published in Belgium.')
    return res


def get_query_input():
    res = ['Which university does Cunninghan Humphreys attend?']
    res.append('Is Columbia University a private university?')
    res.append('Which university does Cunninghan Humphreys attend?')
    res.append('Which 1984 film is featured in John Malkovich\'s filmography?')
    # res.append('Who is the director of Northcote (So Hungover)?')
    # res.append('What is the birthplace of Grover Jones?')
    # res.append('Who is the lead vocalist of the Good Enough?')
    # res.append('Which Richard Beattie film received an Oscar nomination?')
    # res.append('Who is the Rookie of The Year in the 1997 CART season?')
    # res.append('Which model of car is drove by Trevor Bayne?')
    # res.append('Which country was Gael published in?')
    return res


if __name__ == '__main__':
    args = parse_args()
    model = VllmModel(model_name=args.qa_model_path, do_sample=False)
    model = QaModel(model=model
                    , corpus_index_path=args.corpus_index_path
                    , num_retrieved=args.num_retrieved
                    , max_evidence_length=args.max_evidence_length)
    v_inputs = get_verify_input()
    for ins in v_inputs:
        evi = model.verify(ins)
        # print(evi)
        print(evi)

    for ins in get_query_input():
        evi = model.predict(ins)
        print(evi)
'''
CUDA_VISIBLE_DEVICES=2 PYTHONPATH=./ python ./src/QA_inference.py 
'''
