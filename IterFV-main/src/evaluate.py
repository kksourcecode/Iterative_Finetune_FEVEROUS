from sklearn.metrics import classification_report, confusion_matrix
import json
import argparse
import os


def print_evaluation_results(predictions, gt_labels, num_of_classes=3):
    if num_of_classes == 3:
        target_names = ['refutes', 'supports', 'not enough info']
        label_map = {'refutes': 0, 'supports': 1, 'not enough info': 2}
        labels = [label_map[e] for e in gt_labels]
        predictions = [label_map[e] for e in predictions]
        print(classification_report(labels, predictions, target_names=target_names, digits=4))
        matrix = confusion_matrix(gt_labels, predictions)
        print(matrix)
        print()
    elif num_of_classes == 2:
        target_names = ['refutes', 'supports']
        label_map = {'refutes': 0, 'supports': 1}
        labels = [label_map[e] for e in gt_labels]
        predictions = [label_map[e] for e in predictions]
        print(classification_report(labels, predictions, target_names=target_names, digits=4))
        matrix = confusion_matrix(labels, predictions)
        print(matrix)
        print()


def evaluate_hover_by_hops(args, result_file):
    with open(result_file, 'r') as f:
        results = json.load(f)

    with open(os.path.join(args.FV_data_path, args.dataset_name, 'claims', f'{args.split}.json'), 'r') as f:
        dataset = json.load(f)
    #
    id_num_hops_map = {sample['id']: sample['num_hops'] for sample in dataset}

    predictions = {'2_hop': [], '3_hop': [], '4_hop': []}
    all_predictions = []
    gt_labels = {'2_hop': [], '3_hop': [], '4_hop': []}
    all_labels = []
    num = 0
    for sample in results:
        key = f"{id_num_hops_map[sample['id']]}_hop"
        gt_labels[key].append(sample['gold'].strip())
        all_labels.append(sample['gold'].strip())
        if 'prediction' not in sample.keys() or sample['prediction'].strip() not in ['supports', 'refutes']:
            # if sample['gold'] == 'refutes':
            #     sample['prediction'] = 'supports'
            # else:
            #     sample['prediction'] = 'refutes'
            sample['prediction'] = 'refutes'
            num += 1
        all_predictions.append(sample['prediction'].strip())
        predictions[key].append(sample['prediction'].strip())
    print(num)

    target_names = ['refutes', 'supports']
    print(classification_report(all_labels, all_predictions, target_names=target_names, digits=4))

    for key in predictions:
        print(key)
        print_evaluation_results(predictions[key], gt_labels[key], num_of_classes=2)
        print()


def evaluate_feverous(result_file):
    with open(result_file, 'r') as f:
        results = json.load(f)

    predictions = []
    gt_labels = []
    for sample in results:
        gt_labels.append(sample['gold'].strip())
        if sample['prediction'] not in ['supports', 'refutes']:
            if sample['gold'] == 'refutes':
                sample['prediction'] = 'supports'
            else:
                sample['prediction'] = 'refutes'
        predictions.append(sample['prediction'].strip())

    print_evaluation_results(predictions, gt_labels, num_of_classes=2)


def parse_args():
    parser = argparse.ArgumentParser()
    # dataset args
    parser.add_argument('--dataset_name', type=str)
    parser.add_argument('--FV_data_path', type=str)
    parser.add_argument('--result_file', type=str)
    parser.add_argument('--split', type=str, default='dev')
    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = parse_args()
    if args.dataset_name == 'FEVEROUS':
        evaluate_feverous(args.result_file)
    elif args.dataset_name == 'HOVER':
        evaluate_hover_by_hops(args, args.result_file)
    else:
        raise NotImplementedError

'''
python ./src/evaluate.py \
    --dataset_name HOVER \
    --FV_data_path ./FC_datasets \
    --split test \
    --result_file /data/lvxiucheng/caochengyu/Iter/results/iter/STaR-11/HOVER_V=1_N=-1_Llama3.1-8b_iteration_test_v2_deepseek.json
python ./src/evaluate.py \
    --dataset_name FEVEROUS \
    --FV_data_path ./FC_datasets \
    --result_file /home/caochengyu/Iter/results/iter/FEVEROUS_V=1_N=-1_Llama3.1-8b_iteration_dev_vd10.json

python ./src/evaluate.py \
    --dataset_name FEVEROUS \
    --FV_data_path ./FC_datasets \
    --result_file /home/caochengyu/Iter/results/iter/FEVEROUS_V=1_N=-1_Llama3.1-8b_iteration_dev_vdn10.json

python ./src/evaluate.py \
    --dataset_name HOVER \
    --FV_data_path ./FC_datasets \
    --split dev \
    --result_file /home/caochengyu/Iter/results/iter/analyzed_deepseek.json
'''