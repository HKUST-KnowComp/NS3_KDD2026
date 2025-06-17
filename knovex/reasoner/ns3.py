import logging
import math
import numpy as np
from typing import Optional, List
from collections import defaultdict
from random import choice

from torch_geometric.nn import MessagePassing
from knovex.structure.kg.graph import KnowledgeGraph
from torch_geometric.data import Batch
import torch
import copy
from torch import nn
from torch.nn import functional as F

from knovex.structure.kg_embedding.abstract_kge import (
    KnowledgeGraphEmbedding as KGE,
)
from knovex.structure.kg_embedding.extend_complex import ExComplEx
from knovex.reasoner.abstract_reasoner import Reasoner
from knovex.language.tnorm import ProductTNorm, GodelTNorm
from knovex.layers.mlp import MLP
from .query_graph import ConjQueryGraph

logger = logging.getLogger(__name__)

# Fuzzy Inference with Turth values (FIT)
# Make sure there exists relation matrices that are completed kg.

def compute_metrics(B_i, joint_node_F, joint_indices, joint_values, joint_log):
            preidct_tuples = joint_indices.transpose(-1,-2).tolist()
            sorted_value, ranking2id = torch.sort(joint_values, descending=True)
            id2ranking = torch.argsort(ranking2id, dim=-1, descending=False)

            easy_answer_ranks = []
            answer_list = self.formula.easy_answer_list[B_i][joint_node_F] +  self.formula.hard_answer_list[B_i][joint_node_F]
            for joint_easy_ans in answer_list:
                if joint_easy_ans in preidct_tuples:
                    easy_ans_id = preidct_tuples.index(joint_easy_ans)
                    easy_ans_rank = id2ranking[easy_ans_id]
                else:
                    easy_ans_rank = torch.tensor(sorted_value.shape[-1], device=sorted_value.device)
                easy_answer_ranks.append(easy_ans_rank)
            if len(easy_answer_ranks) > 0:
                easy_answer_rank_tensor = torch.stack(easy_answer_ranks, dim=-1)
            hard_answer_ranks = []
            for joint_ans in self.formula.hard_answer_list[B_i][joint_node_F]:
                if joint_ans in preidct_tuples:
                    ans_id = preidct_tuples.index(joint_ans)
                    ans_rank = id2ranking[ans_id]
                    if len(easy_answer_ranks) > 0:
                        ans_rank -= (ans_rank > easy_answer_rank_tensor).sum()
                else:
                    ans_rank = torch.tensor(sorted_value.shape[-1], device=sorted_value.device)
                hard_answer_ranks.append(ans_rank)
            hard_answer_rank_tensor = torch.stack(hard_answer_ranks) + 1
            mrr = torch.mean((1 / hard_answer_rank_tensor).to(torch.float)).item()
            h1 = torch.mean((hard_answer_rank_tensor <= 1).to(torch.float)).item()
            h3 = torch.mean((hard_answer_rank_tensor <= 3).to(torch.float)).item()
            h10 = torch.mean((hard_answer_rank_tensor <= 10).to(torch.float)).item()
            joint_log['mrr'] += mrr
            joint_log['h1'] += h1
            joint_log['h3'] += h3
            joint_log['h10'] += h10
            joint_log['num_queries'] += 1

            return joint_log


lmpnn_config = {'FB15K-237':{'num_layers':1, 'hidden_dim':4096, 'eps':0.1,'depth_shift':0, 'agg_func':'sum','ckpt':'pretrain/FB15K-237/lmpnn-FB15K-237.ckpt' },
                'FB15K':{'num_layers':1, 'hidden_dim':8192, 'eps':0.1,'depth_shift':0, 'agg_func':'sum','ckpt':'pretrain/FB15K/lmpnn-FB15K.ckpt' },
                'NELL':{'num_layers':1, 'hidden_dim':8192, 'eps':0.1,'depth_shift':0, 'agg_func':'sum','ckpt':'pretrain/NELL/lmpnn-NELL.ckpt' }
            }

complex_config = {'FB15K-237':{'embedding_dim':1000, 'margin':10, 'scale':1,'p':1, 'ckpt':'pretrain/FB15K-237/FB15k-237-model-rank-1000-epoch-100-1602508358.pt', 'ex_ckpt': '/home/wzfei/code/KGRRlib/pretrain/FB15K-237/FB15K-237_best_valid.model'},#'ex_nbp/FB15K-237/FB15K-237_ExComplEX_Rank1000_RegN3_Lmbda0.05/best_valid.model' },
                'FB15K':{'embedding_dim':1000, 'margin':10, 'scale':1,'p':1, 'ckpt':'pretrain/FB15K/FB15k-model-rank-1000-epoch-100-1602520745.pt', 'ex_ckpt': 'pretrain/FB15K/FB15K_best_valid.model'},#'ex_nbp/FB15K/FB15K_ExComplEX_Rank1000_RegN3_Lmbda0.05/best_valid.model'},
                'NELL':{'embedding_dim':1000, 'margin':10, 'scale':1,'p':1, 'ckpt':'pretrain/NELL/NELL-model-rank-1000-epoch-100-1602499096.pt', 'ex_ckpt': 'pretrain/NELL/NELL_best_valid.model'},# 'ex_nbp/NELL/NELL_ExComplEX_Rank1000_RegN3_Lmbda0.05/best_valid.model'},
                'FB400K':{'embedding_dim':400, 'margin':10, 'scale':1,'p':1, 'ckpt':'', 'ex_ckpt': 'pretrain/FB400K/best_valid-2.model'},
            }
CACHE_FOLDER = "/home/wzfei/code/KGRRlib/pretrain"


def tnorm_scorelist(score_list, binary_tnorm):
    for i, cur_score in enumerate(score_list):
        if i == 0:
            final_score = cur_score
        else:
            final_score = binary_tnorm(final_score, cur_score)
    return final_score

class NS3(nn.Module, Reasoner):
    def __init__(
        self,
        device,
        dtype,
        domain_size_x,
        domain_size_y,
        kg_name,
        kg = None,
        cache=True,
        **kwargs,
    ):
        super(NS3, self).__init__()
        self.kg: Optional[KnowledgeGraph] = kg
        self.kg_name = kg_name

        self.device = device
        self.dtype = dtype
        self.domain_size_x = domain_size_x
        self.domain_size_y = domain_size_y
        self.cache = True

        self.set_nbp()


    def set_nbp(self):
        self.ex_nbp = ExComplEx(
                num_entities=self.kg.num_entities,
                num_relations=self.kg.num_relations,
                embedding_dim=complex_config['FB15K-237']['embedding_dim'],
                p=complex_config['FB15K-237']['p'],
                margin=complex_config['FB15K-237']['margin'],
                scale=complex_config['FB15K-237']['scale'])
        if complex_config['FB15K-237']['ex_ckpt']:
            self.ex_nbp.load_state_dict(torch.load(complex_config['FB15K-237']['ex_ckpt'], map_location=self.device))
            self.ex_nbp.to(self.device)


    def cache_adaptive_values(self, kg, is_cached=True):
        if is_cached:
            self.cache_ada = torch.load(f"{CACHE_FOLDER}/{kg}/cache_ada.pt")
        else:
            self.cache_ada = torch.zeros(self.ex_nbp.num_entities, self.ex_nbp.num_relations)
            from tqdm import trange

            for h_index in trange(self.ex_nbp.num_entities, desc="Processing entities", unit="entity"):

            # for h_index in range(ex_nbp.num_entities):
                with torch.no_grad():
                    # h_emb, r_emb = origin_nbp._entity_embedding.weight[h_index], origin_nbp._relation_embedding.weight

                    h_emb, r_emb = self.ex_nbp.embeddings[0].weight[h_index], self.ex_nbp.embeddings[1].weight
                    esitimated_tail_emb = self.ex_nbp.estimate_tail_emb(h_emb.unsqueeze(0), r_emb)
                    tail_emb = self.ex_nbp.embeddings[0].weight
                    logits = esitimated_tail_emb @ tail_emb.T
                    init_scaling = torch.logsumexp(logits, -1)
                    for r_index in range(self.ex_nbp.num_relations):
                        # scores = F.softmax(logits[r_index], dim=-1)
                        observed_t_list = list(self.kg.hr2t[(h_index, r_index)])
                        # scaling = len(observed_t_list) / torch.sum(scores[observed_t_list]) if len(observed_t_list) else 1
                        # scaling = logits[r_index][observed_t_list].min() if len(observed_t_list) else init_scaling[r_index]
                        scaling = torch.log(torch.exp(logits[r_index][observed_t_list]).min()) if len(observed_t_list) else init_scaling[r_index]
                        self.cache_ada[h_index, r_index] = scaling 
                torch.cuda.empty_cache()
            torch.save(self.cache_ada, f"{CACHE_FOLDER}/{kg}/cache_ada_exp.pt")
        self.cache_ada = self.cache_ada.to(self.device)

    def forward(self, batch: Batch, is_marginal=False):
        """
        Input pyg graph and output the fuzzy values of the free variables.
        """
        qg = ConjQueryGraph(batch)
        self.cut_domain_K(qg)
        if self.cache:
            self.cache_adaptive_values(self.kg_name, is_cached=self.cache)
        nodef2scores = {}
        for id_node, node_attr in enumerate(qg.node_index):
            if node_attr != 2:
                continue
            marginal_qg = copy.deepcopy(qg)
            f2e = marginal_qg.transform_f2e([id_node])
            marginal_qg.var_assign[id_node] = marginal_qg.var_domain[id_node]['ranking2entity']
            free_nodes = torch.nonzero(qg.node_index == 2, as_tuple=True)[0].tolist()
            nodef2scores[id_node]  = self.infer_EFO1_NLISA(marginal_qg, id_node)
        joint_index, joint_values = self.infer_EFOK(qg, nodef2scores)
            # solve EFO1 
        return free_var_emb

    def scaling_s_tail_prob(self, edge_index, edge_attr, qg, batch_logits):
        if self.cache:
            h_ids, r_ids = qg.node_attr[:, edge_index[0]], edge_attr[:, 0]
            scalings = self.cache_ada[h_ids, r_ids]
            # scaled_scores = batch_scores * scalings.unsqueeze(-1)
            scaled_scores = torch.exp(batch_logits - scalings.unsqueeze(-1))
            clamp_scores = torch.clamp(scaled_scores, 0, 1)
            for i, h_index in enumerate(h_ids):
                    r_index = r_ids[i]
                    observed_t_list = self.kg.hr2t[(h_index, r_index)]
                    if edge_index[1].item() == 2:
                        domain_list = qg.var_assign[edge_index[1].item()][i].tolist()
                    else:
                        domain_list = qg.var_domain[edge_index[1].item()]['ranking2entity'][i].tolist()
                    selected_t_set = set(observed_t_list).intersection(set(domain_list))
                    if len(selected_t_set) > 0:
                        id_rank = qg.var_domain[edge_index[1].item()]['entity2ranking'][i][list(selected_t_set)]
                        clamp_scores[i][id_rank] = 1

            return clamp_scores
        
        to_scale = batch_logits.clone() #(N, num_e/f)
        for i in range(batch_logits.shape[0]):
                    h_index, r_index = self.formula.term_grounded_entity_id_dict[atomic.head.name][i], self.formula.pred_grounded_relation_id_dict[atomic.relation][i]
                    observed_t_list = observed_kg.hr2t[(h_index, r_index)]
                    if 'e' in atomic.tail.name:
                        domain_list = var_domain[atomic.tail.name]['ranking2entity'][i].tolist()
                    else:
                        domain_list = var_assign[atomic.tail.name][i].tolist()
                    selected_t_set = set(observed_t_list).intersection(set(domain_list))
                    #selected_t_set = set(observed_t_list)
                    num_selected = len(selected_t_set)
                    id_rank = var_domain[atomic.tail.name]['entity2ranking'][i][list(selected_t_set)]
                    # scaling = num_selected / torch.sum(batch_scores[i][id_rank]) if num_selected else 1
                    # scaled_tail_pro = batch_scores[i] * scaling
                    # to_do = torch.exp(torch.topk(batch_logits[i], 3)[0]).mean()
                    # to_do = torch.exp(batch_logits[i][id_rank]).mean() if num_selected else torch.exp(batch_logits).sum()
                    to_do = torch.log(torch.exp(batch_logits[i][id_rank]).min()) if num_selected else torch.logsumexp(batch_logits[i],-1)
                    # to_do = torch.log(torch.exp(batch_logits[i][id_rank]).mean()) if num_selected else torch.log(torch.exp(batch_logits).sum())
                    # to_do = torch.exp(batch_logits[i][id_rank]).mean() if num_selected else torch.exp(batch_logits).sum()
                    # scaled_tail_pro = torch.exp(batch_logits[i]) / to_do
                    scaled_tail_pro = torch.exp((batch_logits[i] - to_do) / 1) 
                    clamp_batch_prob = torch.clamp(scaled_tail_pro, 0, 1)
                    clamp_batch_prob[id_rank] = 1
                    to_scale[i] = clamp_batch_prob

        return to_scale
    

    def scaling_v_tail_prob(self, edge_index, edge_attr, qg, batch_logits):
        if qg.node_index[edge_index[1].item()] == 1:
            v_domain_list = qg.var_domain[edge_index[1].item()]['ranking2entity'].tolist()
        else:
            v_domain_list = qg.var_assign[edge_index[1].item()].tolist()

        if self.cache:
            h_ids = qg.var_domain[edge_index[0].item()]['ranking2entity']
            r_ids = edge_attr[:, 0].unsqueeze(-1).repeat(1, h_ids.shape[1]).to(h_ids.device)
            scalings = self.cache_ada[h_ids.reshape(-1), r_ids.reshape(-1)].reshape(h_ids.shape)
            # scaled_scores = batch_scores * scalings.unsqueeze(-1)
            scaled_scores = torch.exp(batch_logits - scalings.unsqueeze(-1))
            clamp_scores = torch.clamp(scaled_scores, 0, 1)
            return scalings, clamp_scores
        

        # clamp_scores = torch.zeros(batch_logits.shape[:2]).to(batch_logits.device)
        to_do = torch.logsumexp(batch_logits, -1)
        batch_hs = var_domain[atomic.head.name]['ranking2entity'].tolist()
        for i, hs in enumerate(batch_hs):
            for j, h in enumerate(hs):
                r = self.formula.pred_grounded_relation_id_dict[atomic.relation][i]
                observed_t_list = observed_kg.hr2t[(h, r)]
                if len(observed_t_list) == 0:
                    continue
                domain_list = v_domain_list[i]
                selected_t_set = set(observed_t_list).intersection(set(domain_list))
                if len(selected_t_set) == 0:
                    continue
                id_rank = var_domain[atomic.tail.name]['entity2ranking'][i][list(selected_t_set)]
                to_do[i][j] = torch.log(torch.exp(batch_logits[i][j][id_rank]).mean())
        to_scale_score = torch.exp((batch_logits - to_do.unsqueeze(-1)) / 1)
        clamp_batch_prob = torch.clamp(to_scale_score, 0, 1)
        # to_scale_score = batch_logits.clone()
        # for i in range(batch_logits.shape[0]):
        #     for j in range(batch_logits.shape[1]):
        #             h_index, r_index = var_domain[atomic.head.name]['ranking2entity'][i][j].item(), self.formula.pred_grounded_relation_id_dict[atomic.relation][i]
        #             observed_t_list = observed_kg.hr2t[(h_index, r_index)]
        #             domain_list = v_domain_list[i]
        #             selected_t_set = set(observed_t_list).intersection(set(domain_list))
        #             num_selected = len(selected_t_set)
        #             id_rank = var_domain[atomic.tail.name]['entity2ranking'][i][list(selected_t_set)]
        #             to_do = torch.log(torch.exp(batch_logits[i][j][id_rank]).mean()) if num_selected else torch.logsumexp(batch_logits[i][j],-1)
        #             scaled_tail_pro = torch.exp((batch_logits[i][j] - to_do) / 1)                    
        #             to_scale_score[i][j] = scaled_tail_pro
        # clamp_batch_prob = torch.clamp(to_scale_score, 0, 1)

        return None, clamp_batch_prob

    def remove_constant_nodes(self, constant_nodes,  qg, node2fuzzy_vec, tnorm):
        indicador = torch.logical_or(constant_nodes.unsqueeze(-2) == qg.edge_index[0,:].unsqueeze(-1),  constant_nodes.unsqueeze(-2) == qg.edge_index[1,:].unsqueeze(-1))
        id_constant_edges = torch.nonzero(indicador.squeeze(), as_tuple=True)[0]
        for id_constant_edge in id_constant_edges[: len(id_constant_edges) // 2]:
            constant_edge_index =  qg.edge_index[:, id_constant_edge]
            constant_edge_atrr = qg.edge_attr[:, id_constant_edge, :]
            rel_emb = self.ex_nbp.get_relation_emb(constant_edge_atrr[:, 0])
            if (qg.node_index[constant_edge_index[0]] == 0).item():
                    head_emb = self.ex_nbp.get_entity_emb(qg.node_attr[:, constant_edge_index[0]])
                    if (qg.node_index[constant_edge_index[1]] == 1).item():
                        tail_emb = self.ex_nbp.get_entity_emb(qg.var_domain[constant_edge_index[1].item()]['ranking2entity'])
                    else:
                        tail_emb = self.ex_nbp.get_entity_emb(qg.var_assign[constant_edge_index[1].item()])
                    esitimated_tail_emb = self.ex_nbp.estimate_tail_emb(head_emb, rel_emb)
                    logits =  torch.bmm(tail_emb, esitimated_tail_emb.unsqueeze(-1)).squeeze()
                    if len(logits.shape) == 1: # avoild shape=1 when batch size = 1
                        logits = logits.unsqueeze(0)
                    # batch_scores = F.softmax(logits, -1)
                    batch_scores = self.scaling_s_tail_prob(constant_edge_index, constant_edge_atrr, qg, logits)
                    update_node = qg.node_index[constant_edge_index[1]].item()
                    if torch.all(constant_edge_atrr[:,1]).item():
                        batch_scores = 1 - batch_scores
                    node2fuzzy_vec[update_node] = tnorm.conjunction(node2fuzzy_vec[update_node], batch_scores)
                    ids_removed = torch.stack([id_constant_edge, id_constant_edge+qg.edge_index.shape[1] // 2], -1)
                    indicator_preserved = torch.ones(qg.edge_index.shape[1], dtype=torch.bool)
                    indicator_preserved[ids_removed] = False
                    qg.edge_index = qg.edge_index[:, indicator_preserved]
                    qg.edge_attr = qg.edge_attr[:, indicator_preserved, :]
            elif (qg.node_index[constant_edge_index[0]] == 1).item():
                raise NotImplementedError

        return qg, node2fuzzy_vec

    def get_node_embedding(self, qg, id_node):
            if qg.node_index[id_node].item() == 1:
                return self.ex_nbp.get_entity_emb(qg.var_domain[id_node]['ranking2entity'])
            elif qg.node_index[id_node].item() == 2:
                return self.ex_nbp.get_entity_emb(qg.var_assign[id_node])
            else:
                raise NotImplementedError

    def remove_leaf_node(self, qg, leaf_node, adjacency_node, node2fuzzy_vec, tnorm):
        ids_selected_edge = [id_edge for id_edge in range(qg.edge_index.shape[1]) if set([qg.edge_index[0][id_edge].item(), qg.edge_index[1][id_edge].item()]) == {leaf_node, adjacency_node}]
        # edges_to_remove = [(u, v, key) for u, v, key, data in qg.edges(keys=True, data=True) if data.get('name') == atomic_name]
        # qg.remove_edges_from(edges_to_remove)

        batch_truth_values_list = []
        for id_selected_edge in ids_selected_edge[: len(ids_selected_edge) // 2]:
            cur_edge_index, cur_edge_attr = qg.edge_index[:, id_selected_edge], qg.edge_attr[:, id_selected_edge, :]
            is_inv =  cur_edge_index[1].item() == leaf_node
            rel_emb = self.ex_nbp.get_relation_emb(cur_edge_attr[:, 0], is_inv)
            head_emb, tail_emb = self.get_node_embedding(qg, cur_edge_index[0].item()), self.get_node_embedding(qg, cur_edge_index[1].item())
            emb_t = self.ex_nbp.estimate_tail_emb(head_emb, rel_emb.unsqueeze(-2))
            logits = torch.bmm(emb_t, tail_emb.transpose(-1,-2))
            atomic_scaling, atomic_truth_values = self.scaling_v_tail_prob(cur_edge_index,cur_edge_attr, qg, logits)
            if leaf_node == cur_edge_index[1]: #atomic.tail.name != e_var
                atomic_truth_values = atomic_truth_values.transpose(-1,-2)
            if torch.all(cur_edge_attr[:, 1]).item():
                atomic_truth_values = 1 - atomic_truth_values
            batch_truth_values_list.append(atomic_truth_values)

            ids_removed = torch.stack([id_selected_edge, id_selected_edge+qg.edge_index.shape[1] // 2], -1) #TODO: form a function
            indicator_preserved = torch.ones(qg.edge_index.shape[1], dtype=torch.bool)
            indicator_preserved[ids_removed] = False
            qg.edge_index = qg.edge_index[:, indicator_preserved]
            qg.edge_attr = qg.edge_attr[:, indicator_preserved, :]

        batch_truth_values = tnorm_scorelist(batch_truth_values_list, tnorm.conjunction)
        batch_truth_values = torch.max(tnorm.conjunction(batch_truth_values, node2fuzzy_vec[leaf_node].unsqueeze(-1)), dim=-2)[0]
        node2fuzzy_vec[adjacency_node] = tnorm.conjunction(node2fuzzy_vec[adjacency_node], batch_truth_values)
        return qg, node2fuzzy_vec
    
    def approximated_search(self, qg, node2fuzzy_vec, tnorm):
        free_node = torch.nonzero(qg.node_index == 2, as_tuple=True)[0].item()
        ordering_e = qg.get_ordering4f(free_node)
        edges2truth_values = {}

        for id_node_e in ordering_e:
            indicador = torch.logical_or(id_node_e == qg.edge_index[0,:],  id_node_e == qg.edge_index[1,:])
            id_cur_edges = torch.nonzero(indicador, as_tuple=True)[0]
            cur_node_truth_values_list = []
            for id_cur_edge in id_cur_edges[:len(id_cur_edges) // 2].tolist():
                connected_node = qg.edge_index[1][id_cur_edge].item() if qg.edge_index[0][id_cur_edge].item() == id_node_e else qg.edge_index[0][id_cur_edge].item()
                cur_edge_index, cur_edge_attr = qg.edge_index[:, id_cur_edge], qg.edge_attr[:, id_cur_edge, :]
                is_inv = cur_edge_index[1].item() == id_node_e
                rel_emb = self.ex_nbp.get_relation_emb(cur_edge_attr[:, 0], is_inv)
                head_emb = self.ex_nbp.get_entity_emb(qg.var_domain[id_node_e]['ranking2entity'])
                # (cur_node, rel/inv_rel, connected_node), always put the cur_node as the head
                if connected_node in qg.var_assign: 
                    tail_emb = self.ex_nbp.get_entity_emb(qg.var_assign[connected_node])
                else:
                    tail_emb = self.ex_nbp.get_entity_emb(qg.var_domain[connected_node]['ranking2entity'])
                emb_t = self.ex_nbp.estimate_tail_emb(head_emb, rel_emb.unsqueeze(-2))
                logits = torch.bmm(emb_t, tail_emb.transpose(-1,-2))
                atomic_scaling, atomic_truth_values = self.scaling_v_tail_prob(cur_edge_index,cur_edge_attr, qg, logits)
                # edges2truth_values caches the truth values for edges, and we transpose the truth values for edges when the edge is an inverse edge
                if is_inv:
                    edges2truth_values[id_cur_edge] = atomic_truth_values.transpose(-1,-2)
                else:
                    edges2truth_values[id_cur_edge] = atomic_truth_values
                # 
                if connected_node not in qg.var_assign:
                    atomic_truth_values = tnorm.conjunction(atomic_truth_values, node2fuzzy_vec[connected_node].unsqueeze(-1))
                    atomic_truth_values, indices = torch.max(atomic_truth_values, dim=-1, keepdim=True)

                atomic_truth_values = 1 - atomic_truth_values if torch.all(cur_edge_attr[:,1]).item() else atomic_truth_values
                cur_node_truth_values_list.append(atomic_truth_values)

            batch_truth_values = tnorm_scorelist(cur_node_truth_values_list, tnorm.conjunction)
            topk_scores, topk_indices  = torch.topk(batch_truth_values, k=1, dim=-2)
            squeezed_topk_indices = topk_indices.squeeze()
            # Assign the searched entities to the current node
            node2fuzzy_vec[id_node_e] = torch.gather(node2fuzzy_vec[id_node_e], dim=-1, index = squeezed_topk_indices)
            for id_cur_edge in id_cur_edges[:len(id_cur_edges) // 2].tolist():
                head, tail = qg.edge_index[:, id_cur_edge].tolist()
                connected_node = tail if head == id_node_e else head
                dim = -1 if tail == id_node_e else -2
                if connected_node in qg.var_assign:
                    edges2truth_values[id_cur_edge] = torch.gather(edges2truth_values[id_cur_edge], dim=dim, index = squeezed_topk_indices.unsqueeze(dim)).squeeze()
                else:
                    assigned_indices = squeezed_topk_indices.unsqueeze(dim).expand(edges2truth_values[id_cur_edge].shape)
                    edges2truth_values[id_cur_edge] = torch.gather(edges2truth_values[id_cur_edge], dim=dim, index = assigned_indices)
            batch_assigned_entity = torch.gather(qg.var_domain[id_node_e]['ranking2entity'], dim=1, index = squeezed_topk_indices)
            qg.var_assign[id_node_e] = batch_assigned_entity.clone()
        # Conjunsction the remaining edges and fuzzy vectors
        id_remain_edges = [i for i in range(qg.edge_index.shape[1] // 2)]
        for node in ordering_e:
            node2fuzzy_vec[free_node] = tnorm.conjunction(node2fuzzy_vec[node], node2fuzzy_vec[free_node])

        for id_edge in id_remain_edges:
            edge_truth_values = 1 - edges2truth_values[id_edge] if torch.all(qg.edge_attr[:, id_edge, 1]).item() else edges2truth_values[id_edge]
            node2fuzzy_vec[free_node] = tnorm.conjunction(edge_truth_values, node2fuzzy_vec[free_node])

        return qg, node2fuzzy_vec

    def infer_EFO1_NLISA(self, qg, target_free_node):
        # node remove
        # var_assign : from the global constraint
        # var_domain : from the local constraint
        # new var_domain : {x: {'entity2ranking':, 'ranking2entity} from the local constraint

        # Remove constant nodes
        # Remove leaf nodes
        # AS for the remaining cyclic 

        #TODO: Support the joint node!
        tnorm = ProductTNorm()

        emb_dict, score_dict = defaultdict(list), {}
        node2fuzzy_vec = {}
        for id_node, node_atrr in enumerate(qg.node_index):
            if node_atrr == 0 or (node_atrr == 2 and id_node != target_free_node):
                continue
            elif node_atrr == 1:
                B, Dim = qg.var_domain[id_node]['ranking2entity'].shape
                node2fuzzy_vec[id_node] = torch.ones((B, Dim), device=self.device)
            elif node_atrr == 2 and id_node == target_free_node:
                B, Dim = qg.var_assign[id_node].shape
                node2fuzzy_vec[id_node] = torch.ones((B, Dim), device=self.device) 

        emb_dict, score_dict = defaultdict(list), {}
        constant_nodes = torch.nonzero(qg.node_index == 0, as_tuple=True)[0]
        qg, node2fuzzy_vec = self.remove_constant_nodes(constant_nodes, qg, node2fuzzy_vec, tnorm)

        #TODO: remove self-loop edges

        while qg.find_leaf_node():
            leaf_node_e = [leaf_node for leaf_node in qg.leaf_nodes if qg.node_index[leaf_node] == 1]
            leaf_node_f = [leaf_node for leaf_node in qg.leaf_nodes if qg.node_index[leaf_node] == 2]
            if len(leaf_node_e) > 0:
                cur_leaf_node, adjacency_node = leaf_node_e[0], list(qg.leaf_nodes[leaf_node_e[0]])[0]
            else: #TODO
                raise NotImplementedError
            qg, node2fuzzy_vec = self.remove_leaf_node(qg, cur_leaf_node, adjacency_node, node2fuzzy_vec, tnorm)
        if qg.edge_index.shape[1] > 0:
            qg, node2fuzzy_vec =self.approximated_search(qg, node2fuzzy_vec, tnorm)

        f_out = node2fuzzy_vec[target_free_node]
        return f_out

    def construt_joint_indices(self, B_i, qg, selected_fs, nodef2scores):
            class LimitUpperBound:
                def __init__(self, max_number, min_number):
                    self.max_number = max_number
                    self.min_number = min_number

                def __call__(self, number):
                    return max(min(number, self.max_number), self.min_number)

            joint_domain_size = len(selected_fs) * self.domain_size_y
            name_merged_node = '_'.join(selected_fs)
            id_f1, id_f2 = [qg.name2node[name_f] for name_f in selected_fs]

            count_f1, count_f2 = nodef2scores[id_f1][B_i].sum().item(), nodef2scores[id_f2][B_i].sum().item()
            limit_upper_bound = LimitUpperBound(nodef2scores[id_f1][B_i].shape[-1], 2)

            scale_eps = 1e-3
            scale = joint_domain_size / ( (count_f1 + scale_eps) * (count_f2 + scale_eps))

            number_floor_f1 =  limit_upper_bound(math.floor(math.sqrt(scale) * count_f1))
            number_floor_f2 = limit_upper_bound(math.floor(math.sqrt(scale) * count_f2))
            number_ceil_f1 = limit_upper_bound(math.ceil(math.sqrt(scale) * count_f1))
            number_ceil_f2 = limit_upper_bound(math.ceil(math.sqrt(scale) * count_f2))

            f1_scores, f1_ids = torch.topk(nodef2scores[id_f1][B_i],  number_ceil_f1)
            f2_scores, f2_ids = torch.topk(nodef2scores[id_f2][B_i], number_ceil_f2)
            f2_indexs, f1_indexs = f2_ids.tolist(), f1_ids.tolist()

            cartesian_product = np.array(np.meshgrid(f1_indexs[:number_floor_f1], f2_indexs[:number_floor_f2])).T.reshape(-1, 2)
            a, b, c = [], [], []
            if number_ceil_f1 > number_floor_f1:
                a = [[f1_ids[-1].item(), f2_id] for f2_id in f2_indexs]
                c.extend(a)
            if number_ceil_f2 > number_floor_f2:
                b = [[f1_id, f2_ids[-1].item()] for f1_id in f1_indexs]
                if len(a) > 0:
                    c.extend(b[:-1])
                else:
                    c.extend(b)
            d = c[:joint_domain_size - number_floor_f1 * number_floor_f2]
            if len(d) > 0:
                padded_cartesian_product = np.concatenate([cartesian_product, np.array(d)], axis=0)
            else:
                padded_cartesian_product = cartesian_product

            assert padded_cartesian_product.shape[0] == joint_domain_size

            f_indices = torch.tensor(padded_cartesian_product, device=f1_ids.device, dtype=torch.int64) # shape: [domain_size * num_f]
            f_indices_origin = torch.gather(qg.var_domain[id_f1]['ranking2entity'][B_i], 0, f_indices[:, 0]), torch.gather(qg.var_domain[id_f2]['ranking2entity'][B_i], 0, f_indices[:, 1]) 

            joint_indices = torch.stack(f_indices_origin, dim=0)
            return name_merged_node, joint_indices

    def update_joint_indices(self, B_i, joint_node_F, joint_indices, joint_values, nodef2scores, var_domain):
        joint_domain_size = int( ((joint_indices.shape[-2] + 1) * joint_indices.shape[-1]) / (joint_indices.shape[-2] ))
        remaining_node2couting = {node: scores[B_i].sum(-1) + 1e-3 for node, scores in nodef2scores.items() if node not in joint_node_F}
        sorted_remain_fs = sorted(remaining_node2couting, key=remaining_node2couting.get, reverse=False)
        append_node_f = sorted_remain_fs[0]

        joint_F_list = joint_node_F.split('_')
        joint_F_list.append(append_node_f)
        indices_f = np.argsort(joint_F_list)
        new_joint_node_F = '_'.join(sorted(joint_F_list))

        append_counting, joint_counting = remaining_node2couting[append_node_f], joint_values.sum(-1) + 1e-3
        scale = joint_domain_size / (append_counting * joint_counting)

        joint_number = max(min(math.floor(math.sqrt(scale) * joint_counting), joint_indices.shape[-1]), 2)
        append_number =  max(min(math.floor(math.sqrt(scale) * append_counting), nodef2scores[append_node_f][B_i].shape[-1]), 2)

        joint_ceil_number = max(min(math.ceil(math.sqrt(scale) * joint_counting), joint_indices.shape[-1]), 2)
        append_ceil_number =  max(min(math.ceil(math.sqrt(scale) * append_counting), nodef2scores[append_node_f][B_i].shape[-1]), 2)

        joint_scores, joint_indices_ids = torch.topk(joint_values,  joint_ceil_number)
        selected_joint_indices  = joint_indices.transpose(-1, -2)[joint_indices_ids, :]
        f1_indexs = joint_indices_ids.tolist()

        append_f_scores, append_f_domain_ids = torch.topk(nodef2scores[append_node_f][B_i],  append_ceil_number)
        append_f_ids = torch.gather(var_domain[append_node_f]['ranking2entity'][B_i], 0, append_f_domain_ids)
        append_f_indexs = append_f_ids.tolist()

        augmented_joint_indices = selected_joint_indices.repeat(append_ceil_number, 1)[:joint_domain_size, :]
        augmented_append_f_ids = append_f_ids.repeat(joint_ceil_number)[:joint_domain_size]

        # updated_joint_indices = torch.cat([augmented_joint_indices, augmented_append_f_ids.unsqueeze(-1)], dim=-1).transpose(-1,-2)
        chunked_old_joint_indices = torch.chunk(augmented_joint_indices, chunks = augmented_joint_indices.shape[-1], dim=1)
        updated_joint_indices_list = []
        for f_node in new_joint_node_F.split('_'):
            if f_node == append_node_f:
                updated_joint_indices_list.append(augmented_append_f_ids.unsqueeze(-1))
            else:
                indice_id = joint_node_F.split('_').index(f_node)
                updated_joint_indices_list.append(chunked_old_joint_indices[indice_id])
        updated_joint_indices = torch.cat(updated_joint_indices_list, dim=-1).transpose(-1,-2)


        return new_joint_node_F, updated_joint_indices


    def infer_EFOK(self,  qg, nodef2scores):
        # joint solve EFOK query. first deterimne the joint domains and judge the joint ranking.

        scores_marginal_f = torch.stack(list(nodef2scores.values()), dim=-2)
        for B_i in range(qg.batch_size):
            # Select two nodes with the smallest product of marginal scores
            cout_product = torch.outer(scores_marginal_f[B_i].sum(dim=-1), scores_marginal_f[B_i].sum(dim=-1))
            cout_product.fill_diagonal_(float('inf'))            
            min_value = torch.min(cout_product)
            min_indices = torch.nonzero(cout_product == min_value)[0]
            selected_fs = [f'f{f_id+1}' for f_id in min_indices.tolist()]
            name_merged_node, joint_indices = self.construt_joint_indices(B_i, qg, selected_fs, nodef2scores)
            # Construt the new query graph
            qg.merge_nodes(selected_fs, name_merged_node, joint_indices)
            # joint indices for selected_f_sets

            for step in range(1, scores_marginal_f.shape[1]):
                joint_values = self.infer_EFO1_NLISA(qg, len(qg.node_index)-1)
                if step < scores_marginal_f.shape[1]-1:
                    joint_node_F, joint_indices = self.update_joint_indices(B_i, joint_node_F, joint_indices, joint_values, nodef2scores, qg.var_domain)
                    # selected_f_sets = {int(fi[1:])-1 for fi in joint_node_F.split('_')}
                    # dummy_f_sets = set(range(scores_marginal_f.shape[1])).difference(selected_f_sets)
                    # pseudo_qg_f = copy.deepcopy(qg)
                    # dummy_f2target = pseudo_qg_f.dummy_f_sets(dummy_f_sets)
                    # cur_var_domain = copy.deepcopy(var_domain)
                    # for dummy_f, target in dummy_f2target.items():
                    #     cur_var_domain[target] = qg.var_domain[dummy_f]
                    #     del cur_var_domain[dummy_f]
                    pseudo_qg_f = copy.deepcopy(qg) # TODO: marginal query
                    cur_var_domain = copy.deepcopy(var_domain)

            joint_log = self.compute_metrics(B_i, joint_node_F, joint_indices, joint_values, joint_log)


        return joint_log

    def eval_all_entity_scores():
        pass

    def train_loss():
        pass

    def compute_edge_constraint(self, edge_attr, nbp, observed_kg, is_inv=False):
        rel_id = edge_attr[:, 0]
        # rel_emb = nbp.get_ex_relation_emb(rel_id, is_inv)
        rel_emb = nbp.get_relation_emb(rel_id, is_inv)
        to_score_emb = nbp.embeddings[0].weight.data

        ex_rel_emb = F.relu(nbp.score_rt.fc_r(rel_emb)) # Exend!
        ex_to_score_emb = F.relu(nbp.score_rt.fc_e(to_score_emb))

        rank = ex_rel_emb.shape[-1] // 2
        lhs = ex_to_score_emb[:, :rank], ex_to_score_emb[:, rank:]
        rel = ex_rel_emb[:, :rank], ex_rel_emb[:, rank:]
        logits = (
            rel[0] @ lhs[0].transpose(0, 1) +
            rel[1]  @ lhs[1].transpose(0, 1)
        )
        # logits = rel_emb @ to_score_emb.transpose(0,1)
        if torch.all(edge_attr[:, 1]).item():
            scaled_prob = 1 - F.sigmoid(logits)
        else:
            scaled_prob = F.sigmoid(logits)
            # batch_scores = F.softmax(logits, dim=-1)
            # scaled_prob = self.scaling_rel_prob(atomic, is_inv, batch_scores, observed_kg)
        return scaled_prob

    def cut_domain_K(self, qg):

        tnorm = ProductTNorm()

        e_nodes = [id_node for id_node, node in qg.node2name.items() if 'e' in node or 'f' in node]
        var_domain =  {var: [] for var in e_nodes}

        # use relation constraint to cut domain of variables.
        # for conj_edges_fs in qg.n_edges_f:
        #     conj_constraint_score = None
        #     conj_score_fs = {node : None for node in qg.node_dict if 'f' in node}
        #     for f, conj_edges_f in conj_edges_fs.items():
        #         for edge_f in conj_edges_f:
        #             if '!' in edge_f:
        #                 continue
        #             atomic = qg.edge2atomic[edge_f]
        #             constaint_score = self.compute_edge_constraint(atomic, f, nbp, observed_kg)
        #             if conj_score_fs[f] == None:
        #                 conj_score_fs[f] = constaint_score
        #             else:
        #                 conj_score_fs[f] = tnorm.conjunction(conj_score_fs[f], constaint_score)
        #         if disj_score_fs[f] == None:
        #             disj_score_fs[f]  = conj_score_fs[f]
        #         else:
        #             disj_score_fs[f] = tnorm.disjunction(disj_score_fs[f], conj_score_fs[f])

        # for f, disj_score_f in disj_score_fs.items():
        #     ranked_entity_ids = torch.argsort(disj_score_f, dim=-1, descending=True)
        #     # entity_rankings[entity_id] = {rankings} of the entity
        #     entity_rankings = torch.argsort(ranked_entity_ids, dim=-1, descending=False)
        #     qg.var_domain[f] = {'entity2ranking':entity_rankings, 'ranking2entity':ranked_entity_ids[:,:num_domain]}

        var_nodes = torch.nonzero(qg.node_index != 0, as_tuple=True)[0]
        for var_node in var_nodes.tolist():
            idx_selected_edges = torch.nonzero(torch.logical_or(qg.edge_index[0] == var_node, qg.edge_index[1] == var_node), as_tuple=True)[0]
            for cur_edge_idx in idx_selected_edges[:len(idx_selected_edges) // 2].tolist():
                cur_edge = qg.edge_index[:,cur_edge_idx]
                cur_edge_attr = qg.edge_attr[:,cur_edge_idx,:]
                if  torch.all(cur_edge_attr[:,1]):
                    continue # no need to cut domain for negated edges
                is_inv = var_node != cur_edge[1].item()
                scores = self.compute_edge_constraint(cur_edge_attr, self.ex_nbp, self.kg, is_inv)
                var_domain[var_node].append(scores)

            final_constraint_score = tnorm_scorelist(var_domain[var_node], tnorm.conjunction)
            ranked_entity_ids = torch.argsort(final_constraint_score, dim=-1, descending=True)
            # entity_rankings[entity_id] = {rankings} of the entity
            entity_rankings = torch.argsort(ranked_entity_ids, dim=-1, descending=False)
            domain_size = self.domain_size_x if qg.node_index[var_node] == 1 else self.domain_size_x
            qg.var_domain[var_node] = {'entity2ranking':entity_rankings, 'ranking2entity':ranked_entity_ids[:,:domain_size]}


