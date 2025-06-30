import argparse
import os.path as osp
from collections import defaultdict
from copy import deepcopy
import copy

import torch
import json
import math
import tqdm
import pandas as pd

from tqdm import tqdm
from torch.utils.data import DataLoader
from knovex.utils.dataloader import PyGAADataset, PyGAACollator
from knovex.structure.kg.graph import KnowledgeGraph
from knovex.structure.kg.index import KGIndex
from knovex.language.efo_lang import Disjunction, Conjunction, EFOQuery
from knovex.reasoner.ns3 import NS3

torch.autograd.set_detect_anomaly(True)

parser = argparse.ArgumentParser()
parser.add_argument("--sleep", type=int, default=0)
parser.add_argument("--ckpt", type=str, default='/home/wzfei/code/KGRRlib/ckpt/FB15k-237/FIT/torch_0.01_0.001.ckpt')
parser.add_argument("--batch_size", type=int, default=32)
parser.add_argument("--cuda", type=int, default=0)
parser.add_argument("--data_folder", type=str, default='data/KG&queries')
parser.add_argument("--kg_name", type=str, default='FB15K-237')
parser.add_argument("--mode", type=str, default='test', choices=['valid', 'test'])
parser.add_argument("--e_norm", type=str, default='Godel', choices=['Godel', 'product'])
parser.add_argument("--c_norm", type=str, default='product', choices=['Godel', 'product'])
parser.add_argument("--domain_size_x", type=int, default=1000)
parser.add_argument("--domain_size_y", type=int, default=1000)
parser.add_argument("--formula", type=str, default=None)
parser.add_argument("--start", type=int, default=0)
parser.add_argument("--end", type=int, default=14)
negation_list = ['(r1(s1,f))&(!(r2(s2,f)))', '((r1(s1,f))&(r2(s2,f)))&(!(r3(s3,f)))', '((r1(s1,e1))&(!(r2(s2,e1))))&(r3(e1,f))', '((r1(s1,e1))&(r2(e1,f)))&(!(r3(s2,f)))', '((r1(s1,e1))&(!(r2(e1,f))))&(r3(s2,f))']

def log_add_metric(add_log, mrr, h1, h3, h10, mul_mrr, h1_1, h3_3, h10_10):
    add_log['MRR'] += mrr
    add_log['HITS1'] += h1
    add_log['HITS3'] += h3
    add_log['HITS10'] += h10
    add_log['num_queries'] += 1
    add_log['couple_MRR'] += mul_mrr
    add_log['HITS1*1'] += h1_1
    add_log['HITS3*3'] += h3_3
    add_log['HITS10*10'] += h10_10
    return add_log

def ranking2metrics(ranking, easy_ans, hard_ans, ranking_device):
    num_hard = len(hard_ans)
    num_easy = len(easy_ans)
    assert len(set(hard_ans).intersection(set(easy_ans))) == 0
    # only take those answers' rank
    # total_ans = torch.cat([torch.cat(easy_ans, dim=-1),torch.cat(hard_ans, dim=-1)],dim=-1)
    cur_ranking = ranking[list(easy_ans) + list(hard_ans)]
    cur_ranking, indices = torch.sort(cur_ranking)
    masks = indices >= num_easy
    answer_list = torch.arange(num_hard + num_easy).to(torch.float).to(ranking_device)
    cur_ranking = cur_ranking - answer_list + 1
    # filtered setting: +1 for start at 0, -answer_list for ignore other answers
    cur_ranking = cur_ranking[masks]
    # only take indices that belong to the hard answers
    mrr = torch.mean(1. / cur_ranking).item()
    h1 = torch.mean((cur_ranking <= 1).to(torch.float)).item()
    h3 = torch.mean((cur_ranking <= 3).to(torch.float)).item()
    h10 = torch.mean(
        (cur_ranking <= 10).to(torch.float)).item()
    return mrr, h1, h3, h10

def compute_single_evaluation(fof, batch_ans_tensor, n_entity, eval_device, var_domain):
    argsort = torch.argsort(batch_ans_tensor, dim=-1, descending=True)
    ranking = argsort.clone().to(torch.float).to(eval_device)
    ranking = ranking.scatter_(2, argsort, torch.arange(n_entity).to(torch.float).
                               repeat(argsort.shape[0], argsort.shape[1], 1).to(eval_device))
    two_marginal_logs = defaultdict(float)
    one_marginal_logs = defaultdict(float)
    no_marginal_logs = defaultdict(float)
    f_str_list = [f'f{i + 1}' for i in range(batch_ans_tensor.shape[-2])]
    f_str = '_'.join(f_str_list)
    easy_answer_list = [easy_ans.tolist() for easy_ans in fof[1]]
    hard_answer_list = [hard_ans.tolist() for hard_ans in fof[2]]

    if batch_ans_tensor.shape[-2] == 1:
        with torch.no_grad():
            ranking.squeeze_()
            for i in range(batch_ans_tensor.shape[0]):
                # ranking = ranking.scatter_(0, argsort, torch.arange(n_entity).to(torch.float))
                easy_ans = [instance[0] for instance in easy_answer_list[i]]
                hard_ans = [instance[0] for instance in hard_answer_list[i]]
                mrr, h1, h3, h10 = ranking2metrics(ranking[i], easy_ans, hard_ans, eval_device)
                two_marginal_logs['MRR'] += mrr
                two_marginal_logs['HITS1'] += h1
                two_marginal_logs['HITS3'] += h3
                two_marginal_logs['HITS10'] += h10
            two_marginal_logs['num_queries'] += batch_ans_tensor.shape[0]
            return two_marginal_logs, one_marginal_logs, no_marginal_logs
    else:
        with torch.no_grad():
            three_marginal_logs, two_marginal_logs, one_marginal_logs, no_marginal_logs = evaluate_batch_joint(
                ranking, easy_answer_list, hard_answer_list, eval_device, f_str, var_domain)
            return three_marginal_logs, two_marginal_logs, one_marginal_logs, no_marginal_logs

def evaluate_batch_joint(final_ranking, easy_ans_list, hard_ans_list, device, f_str, var_domain=None):
    """
    final_ranking: batch * free_num * nentity
    """
    two_marginal_logs, three_marginal_logs  = defaultdict(float), defaultdict(float)
    one_marginal_logs, no_marginal_logs = defaultdict(float), defaultdict(float)
    for i in range(final_ranking.shape[0]):
        easy_ans = easy_ans_list[i]  # A list of list, each list is an instance.
        hard_ans = hard_ans_list[i]
        num_easy, num_hard = len(easy_ans), len(hard_ans)
        #  assert len(set(hard_ans).intersection(set(easy_ans))) == 0
        full_ans = easy_ans + hard_ans
        full_ans_tensor = torch.tensor(full_ans).to(device).transpose(0, 1)
        marginal_easy_ans_list, marginal_hard_ans_list = [], []
        couple_filtered_list = []
        marginal_exist_num = 0
        marginal_stored = []
        ans2id = {f"f{_+1}": {} for _ in range(final_ranking.shape[1])}
        for j in range(final_ranking.shape[1]):
            marginal_easy_ans, marginal_full_ans = set([easy_instance[j] for easy_instance in easy_ans]), \
                set([full_instance[j] for full_instance in full_ans])
            marginal_hard_ans = marginal_full_ans - marginal_easy_ans
            marginal_easy_ans_list.append(marginal_easy_ans)
            marginal_hard_ans_list.append(marginal_hard_ans)
            if var_domain == None:
                marginal_ans_ranking = final_ranking[i, j][list(marginal_easy_ans) + list(marginal_hard_ans)]
            else:
                top_rank, top_id = torch.topk(final_ranking[i, j], 1) # use for padding
                marginal_easy_ans_id = [var_domain[f'f{j+1}']['entity2ranking'][i][ans].item() for ans in marginal_easy_ans]
                marginal_easy_ans_id = [ans_id if ans_id <= top_rank.item() else top_id.item() for ans_id in marginal_easy_ans_id  ]
                ans2id[f'f{j+1}'].update({ans:marginal_easy_ans_id[i] for i, ans in enumerate(marginal_easy_ans)})
                marginal_hard_ans_id = [var_domain[f'f{j+1}']['entity2ranking'][i][ans].item() for ans in marginal_hard_ans]
                marginal_hard_ans_id = [ans_id if ans_id <= top_rank.item() else top_id.item() for ans_id in marginal_hard_ans_id  ]
                ans2id[f'f{j+1}'].update({ans:marginal_hard_ans_id[i] for i, ans in enumerate(marginal_hard_ans)})

                marginal_ans_ranking = final_ranking[i, j][marginal_easy_ans_id + marginal_hard_ans_id]
            marginal_num_hard, marginal_num_easy = len(marginal_hard_ans), len(marginal_easy_ans)
            sort_marginal_ranking, marginal_indices = torch.sort(marginal_ans_ranking)
            marginal_masks = marginal_indices >= marginal_num_easy
            marginal_answer_list = torch.arange(
                marginal_num_hard + marginal_num_easy).to(torch.float).to(device)
            filtered_marginal_ranking = sort_marginal_ranking - marginal_answer_list + 1
            # filtered setting: +1 for start at 0, -answer_list for ignore other answers
            adjusted_marginal_all_ranking = final_ranking[i, j].clone().to(device)
            if var_domain == None:
                adjusted_marginal_all_ranking[list(marginal_easy_ans) + list(marginal_hard_ans)] = \
                torch.gather(filtered_marginal_ranking, dim=0, index=marginal_indices.argsort())
            else:
                adjusted_marginal_all_ranking[marginal_easy_ans_id + marginal_hard_ans_id] = \
                torch.gather(filtered_marginal_ranking, dim=0, index=marginal_indices.argsort())
            couple_filtered_list.append(adjusted_marginal_all_ranking) # couple_filtered_list.append(final_ranking[i, j].clone())
            #  Compute the marginal ranking first
            if len(marginal_hard_ans) == 0:  # There is really possibility that no marginal hard answer
                pass
            else:
                marginal_exist_num += 1
                marginal_hard_ranking = filtered_marginal_ranking[marginal_masks]
                marginal_mrr = torch.mean(1. / marginal_hard_ranking).item()
                marginal_h1 = torch.mean((marginal_hard_ranking <= 1).to(torch.float)).item()
                marginal_h3 = torch.mean((marginal_hard_ranking <= 3).to(torch.float)).item()
                marginal_h10 = torch.mean(
                    (marginal_hard_ranking <= 10).to(torch.float)).item()
                marginal_stored.append([marginal_mrr, marginal_h1, marginal_h3, marginal_h10])
        marginal_filtered_joint_rank = torch.stack(couple_filtered_list, dim=0)  # free_num * nentity
        if var_domain == None:
            m_j_ranking = torch.gather(
                marginal_filtered_joint_rank, dim=1, index=torch.tensor(hard_ans).to(device).transpose(0, 1))
        else:
            hard_ans_id = copy.deepcopy(hard_ans)
            for k in range(len(hard_ans)):
                hard_ans_id[k] =  [ans2id[f'f{__+1}'][ans_f] for __, ans_f in enumerate(hard_ans[k])]
            m_j_ranking = torch.gather(
                marginal_filtered_joint_rank, dim=1, index=torch.tensor(hard_ans_id).to(device).transpose(0, 1))
        #  free_num * hard_num

        couple_mrr = torch.mean(torch.sqrt(torch.prod((1. / m_j_ranking), dim=0))).item()
        couple_h1 = torch.mean(torch.prod((m_j_ranking <= 1).to(torch.float), dim=0)).item()
        couple_h3 = torch.mean(torch.prod((m_j_ranking <= 3).to(torch.float), dim=0)).item()
        couple_h10 = torch.mean(torch.prod((m_j_ranking <= 10).to(torch.float), dim=0)).item()

        #  Compute the hard joint ranking
        if var_domain == None:
            couple_ans_ranking = torch.gather(final_ranking[i], dim=1, index=full_ans_tensor)  # free_num * ans
        else:
            easy_ans_id = copy.deepcopy(easy_ans)
            for k in range(len(easy_ans)):
                easy_ans_id[k] =  [ans2id[f'f{__+1}'][ans_f] for __, ans_f in enumerate(easy_ans[k])]
            full_ans_id_tensor = torch.tensor(easy_ans_id + hard_ans_id).to(device).transpose(0, 1)
            couple_ans_ranking = torch.gather(final_ranking[i], dim=1, index=full_ans_id_tensor)  # free_num * ans

        add_ans_ranking = torch.sum(couple_ans_ranking, dim=0)  # ans
        final_ans_ranking = []      
        for i, add_rank in enumerate(add_ans_ranking):
            final_rank = add_ans_ranking[i].clone()
            for k in range(1, couple_ans_ranking.shape[0]):
                final_rank *= (add_rank + k) / (k+1)
            # if final_ans_ranking.count(final_rank) > 0:
            #     final_rank += final_ans_ranking.count(final_rank) 
            final_ans_ranking.append(final_rank)
        final_ans_ranking = torch.stack(final_ans_ranking)

        sort_ans_ranking, indices = torch.sort(final_ans_ranking)
        masks = indices >= num_easy
        cur_ranking = final_ans_ranking[num_easy:].clone()
        for i_hard in range(cur_ranking.shape[0]):
            if cur_ranking[i_hard] - (cur_ranking[i_hard] > final_ans_ranking).sum() < 0:
                continue
            cur_ranking[i_hard] -= (cur_ranking[i_hard] > final_ans_ranking ).sum()
        cur_ranking += 1
        mrr = torch.mean(1. / cur_ranking).item()
        if math.isinf(mrr):
            print("warning: mrr is inf")
        h1 = torch.mean((cur_ranking <= 1).to(torch.float)).item()
        h3 = torch.mean((cur_ranking <= 3).to(torch.float)).item()
        h10 = torch.mean(
            (cur_ranking <= 10).to(torch.float)).item()
        if marginal_exist_num == 0:
            no_marginal_logs = log_add_metric(
                no_marginal_logs, mrr, h1, h3, h10, couple_mrr, couple_h1, couple_h3, couple_h10)
        elif marginal_exist_num == 1:
            one_marginal_logs = log_add_metric(
                one_marginal_logs, mrr, h1, h3, h10, couple_mrr, couple_h1, couple_h3, couple_h10)
            one_marginal_logs['marginal_MRR'] += marginal_stored[0][0]
            one_marginal_logs['marginal_HITS1'] += marginal_stored[0][1]
            one_marginal_logs['marginal_HITS3'] += marginal_stored[0][2]
            one_marginal_logs['marginal_HITS10'] += marginal_stored[0][3]
        elif marginal_exist_num == 2:
            two_marginal_logs = log_add_metric(
                two_marginal_logs, mrr, h1, h3, h10, couple_mrr, couple_h1, couple_h3, couple_h10)
            # assert h10 <= couple_h10
            two_marginal_logs['marginal_MRR'] += marginal_stored[0][0] / 2
            two_marginal_logs['marginal_MRR'] += marginal_stored[1][0] / 2
            two_marginal_logs['marginal_HITS1'] += marginal_stored[0][1] / 2
            two_marginal_logs['marginal_HITS1'] += marginal_stored[1][1] / 2
            two_marginal_logs['marginal_HITS3'] += marginal_stored[0][2] / 2
            two_marginal_logs['marginal_HITS3'] += marginal_stored[1][2] / 2
            two_marginal_logs['marginal_HITS10'] += marginal_stored[0][3] / 2
            two_marginal_logs['marginal_HITS10'] += marginal_stored[1][3] / 2
        elif marginal_exist_num == 3:
            three_marginal_logs = log_add_metric(
                three_marginal_logs, mrr, h1, h3, h10, couple_mrr, couple_h1, couple_h3, couple_h10)
            # assert h10 <= couple_h10
            three_marginal_logs['marginal_MRR'] += marginal_stored[0][0] / 3
            three_marginal_logs['marginal_MRR'] += marginal_stored[1][0] / 3
            three_marginal_logs['marginal_MRR'] += marginal_stored[2][0] / 3
            three_marginal_logs['marginal_HITS1'] += marginal_stored[0][1] / 3
            three_marginal_logs['marginal_HITS1'] += marginal_stored[1][1] / 3
            three_marginal_logs['marginal_HITS1'] += marginal_stored[2][1] / 3
            three_marginal_logs['marginal_HITS3'] += marginal_stored[0][2] / 3
            three_marginal_logs['marginal_HITS3'] += marginal_stored[1][2] / 3
            three_marginal_logs['marginal_HITS3'] += marginal_stored[2][2] / 3
            three_marginal_logs['marginal_HITS10'] += marginal_stored[0][3] / 3
            three_marginal_logs['marginal_HITS10'] += marginal_stored[1][3] / 3
            three_marginal_logs['marginal_HITS10'] += marginal_stored[2][3] / 3

    return three_marginal_logs, two_marginal_logs, one_marginal_logs, no_marginal_logs


if __name__ == "__main__":
    args = parser.parse_args()
    print(args)
    if 'NELL' in args.data_folder:
        torch.set_default_dtype(torch.float16)
        dtype = torch.float16
    else:
        dtype = torch.float32

    if args.cuda < 0:
        cuda_device = torch.device('cpu')
    else:
        cuda_device = torch.device('cuda:{}'.format(args.cuda))
    kg_index = KGIndex.load(osp.join(args.data_folder, f'{args.kg_name}/kgindex.json'))
    train_kg = KnowledgeGraph.create(triple_files=f"{args.data_folder}/{args.kg_name}/train_kg.tsv", kgindex=kg_index)
    NS_model = NS3(cuda_device, dtype, domain_size_x=args.domain_size_x, domain_size_y=args.domain_size_y, kg = train_kg, kg_name=args.kg_name)
    all_formula_data = pd.read_csv(osp.join(args.data_folder, 'DNF_EFO3_small_14_final.csv'))
    for i, row in tqdm(all_formula_data.iterrows(), total=len(all_formula_data)):
        formula_id = row['formula_id']
        formula_path = osp.join(args.data_folder, f'{args.kg_name}/test_{formula_id}_EFO3-small_qaa.json')

        if not osp.exists(formula_path):
            print(f'Warnings,{formula_path} not exists!')
            continue
        dataset = PyGAADataset(formula_path)
        dataloader = DataLoader(
            dataset.get_datalist_by_lstr(
                list(dataset._data_query_dict.keys())
            ),
            batch_size=args.batch_size,
            collate_fn=PyGAACollator(),
            shuffle=False
        )
        all_joint_log_marginal, all_joint_log= defaultdict(float), defaultdict(float)
        for batch_query in tqdm(dataloader):
            torch.cuda.empty_cache()    
            with torch.no_grad():
                results, logs = NS_model.forward(batch_query, is_joint=True)
                batch_ans_tensor = results['margical_values'] # batch_size * X * n_entity
            for metric in logs['marginal_log']:
                all_joint_log_marginal[metric] += logs['marginal_log'][metric]
            for metric in logs['joint_log']:
                all_joint_log[metric] += logs['joint_log'][metric]
        joint_metrics = ['mrr', 'h1', 'h3', 'h10']
        for key in  all_joint_log_marginal:
            if key in joint_metrics:
                print(key, all_joint_log_marginal[key] / all_joint_log_marginal['num_queries'])        

        for key in  all_joint_log:
            if key in joint_metrics:
                print(key, all_joint_log[key] / all_joint_log['num_queries'])
