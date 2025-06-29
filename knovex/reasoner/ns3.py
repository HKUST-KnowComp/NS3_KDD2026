"""Neural Symbolic Solver for Existential First-Order Logic (NS3).

This module implements a neural symbolic solver for existential first-order logic queries
over knowledge graphs. It uses a combination of neural networks and symbolic reasoning
to efficiently answer complex logical queries.

The main components are:
- Neural embedding model for entities and relations
- Fuzzy logic for handling uncertainty
- Domain pruning for efficient search
"""

import logging
import math
import numpy as np
from typing import Optional, List, Dict, Tuple, Any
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

def batch_matmul(A, B):
    # 检查 A 和 B 的维度
    if A.dim() == 2 and B.dim() == 2:  # 如果都是2D矩阵
        return torch.matmul(A, B)
    elif A.dim() == 3 and B.dim() == 3:  # 如果都是3D矩阵
        return torch.bmm(A, B)
    else:
        raise ValueError("Input tensors must be 2D or 3D.")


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


# Configuration for different datasets
DATASET_CONFIGS = {
    'FB15K-237': {
        'lmpnn': {
            'num_layers': 1,
            'hidden_dim': 4096,
            'eps': 0.1,
            'depth_shift': 0,
            'agg_func': 'sum',
            'ckpt': 'pretrain/FB15K-237/lmpnn-FB15K-237.ckpt'
        },
        'complex': {
            'embedding_dim': 1000,
            'margin': 10,
            'scale': 1,
            'p': 1,
            'ckpt': 'pretrain/FB15K-237/FB15k-237-model-rank-1000-epoch-100-1602508358.pt',
            'ex_ckpt': '/home/wzfei/code/KGRRlib/pretrain/FB15K-237/FB15K-237_best_valid.model'
        }
    },
    'FB15K': {
        'lmpnn': {
            'num_layers': 1,
            'hidden_dim': 8192,
            'eps': 0.1,
            'depth_shift': 0,
            'agg_func': 'sum',
            'ckpt': 'pretrain/FB15K/lmpnn-FB15K.ckpt'
        },
        'complex': {
            'embedding_dim': 1000,
            'margin': 10,
            'scale': 1,
            'p': 1,
            'ckpt': 'pretrain/FB15K/FB15k-model-rank-1000-epoch-100-1602520745.pt',
            'ex_ckpt': 'pretrain/FB15K/FB15K_best_valid.model'
        }
    },
    'NELL': {
        'lmpnn': {
            'num_layers': 1,
            'hidden_dim': 8192,
            'eps': 0.1,
            'depth_shift': 0,
            'agg_func': 'sum',
            'ckpt': 'pretrain/NELL/lmpnn-NELL.ckpt'
        },
        'complex': {
            'embedding_dim': 1000,
            'margin': 10,
            'scale': 1,
            'p': 1,
            'ckpt': 'pretrain/NELL/NELL-model-rank-1000-epoch-100-1602499096.pt',
            'ex_ckpt': 'pretrain/NELL/NELL_best_valid.model'
        }
    }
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
    """Neural Symbolic Solver for Existential First-Order Logic.
    
    This class implements a neural symbolic solver that combines neural embeddings
    with symbolic reasoning to answer existential first-order logic queries over
    knowledge graphs.

    Args:
        device: The device to run computations on (CPU/GPU)
        dtype: Data type for tensors (float32/float16)
        domain_size_x: Size of domain for variable x
        domain_size_y: Size of domain for variable y  
        kg_name: Name of the knowledge graph dataset
        kg: Optional KnowledgeGraph instance
        cache: Whether to use caching for adaptive values
        **kwargs: Additional arguments
    """

    def __init__(
        self,
        device: torch.device,
        dtype: torch.dtype,
        domain_size_x: int,
        domain_size_y: int, 
        kg_name: str,
        kg: Optional[KnowledgeGraph] = None,
        cache: bool = True,
        **kwargs: Any
    ):
        super(NS3, self).__init__()
        
        # Store initialization parameters
        self.device = device
        self.dtype = dtype
        self.domain_size_x = domain_size_x
        self.domain_size_y = domain_size_y
        self.kg_name = kg_name
        self.kg = kg
        self.cache = cache

        # Load dataset specific configuration
        if kg_name not in DATASET_CONFIGS:
            raise ValueError(f"Dataset {kg_name} not supported. Available datasets: {list(DATASET_CONFIGS.keys())}")
        self.config = DATASET_CONFIGS[kg_name]

        # Initialize neural embedding model
        self.set_nbp()

    def set_nbp(self) -> None:
        """Initialize the neural embedding model with dataset specific configuration."""
        if not self.kg:
            raise ValueError("Knowledge graph must be provided to initialize embeddings")
            
        self.ex_nbp = ExComplEx(
            num_entities=self.kg.num_entities,
            num_relations=self.kg.num_relations,
            embedding_dim=self.config['complex']['embedding_dim'],
            p=self.config['complex']['p'],
            margin=self.config['complex']['margin'],
            scale=self.config['complex']['scale']
        )

        # Load pretrained weights if available
        if self.config['complex']['ex_ckpt']:
            try:
                state_dict = torch.load(
                    self.config['complex']['ex_ckpt'],
                    map_location=self.device
                )
                self.ex_nbp.load_state_dict(state_dict)
                self.ex_nbp.to(self.device)
                logger.info(f"Loaded pretrained weights from {self.config['complex']['ex_ckpt']}")
            except Exception as e:
                logger.warning(f"Failed to load pretrained weights: {str(e)}")

    def cache_adaptive_values(self, kg: str, is_cached: bool = True) -> None:
        """Cache adaptive values for efficient computation.
        
        This method caches values used in the neural symbolic solver to avoid
        recomputing them during inference. It either loads cached values from disk
        or computes and saves them if not already cached.

        Args:
            kg: Name of the knowledge graph dataset
            is_cached: Whether to load from cache (True) or recompute (False)

        Raises:
            FileNotFoundError: If cache file not found when is_cached=True
            RuntimeError: If computation fails when is_cached=False
        """
        cache_path = f"{CACHE_FOLDER}/{kg}/cache_ada.pt"

        if is_cached:
            try:
                self.cache_ada = torch.load(cache_path)
                logger.info(f"Loaded cached adaptive values from {cache_path}")
            except FileNotFoundError:
                logger.warning(f"Cache file {cache_path} not found, computing values...")
                is_cached = False
            except Exception as e:
                raise RuntimeError(f"Failed to load cache: {str(e)}")

        if not is_cached:
            try:
                self.cache_ada = torch.zeros(
                    self.ex_nbp.num_entities,
                    self.ex_nbp.num_relations,
                    device=self.device
                )
                
                from tqdm import trange
                for h_index in trange(self.ex_nbp.num_entities, desc="Computing adaptive values", unit="entity"):
                    with torch.no_grad():
                        h_emb = self.ex_nbp.embeddings[0].weight[h_index]
                        r_emb = self.ex_nbp.embeddings[1].weight
                        tail_emb = self.ex_nbp.embeddings[0].weight
                        
                        # Compute estimated tail embeddings
                        estimated_tail_emb = self.ex_nbp.estimate_tail_emb(
                            h_emb.unsqueeze(0), 
                            r_emb
                        )
                        
                        # Compute logits and scaling
                        logits = estimated_tail_emb @ tail_emb.T
                        init_scaling = torch.logsumexp(logits, -1)
                        
                        # Process each relation
                        for r_index in range(self.ex_nbp.num_relations):
                            observed_t_list = list(self.kg.hr2t[(h_index, r_index)])
                            if observed_t_list:
                                scaling = torch.log(torch.exp(logits[r_index][observed_t_list]).min())
                            else:
                                scaling = init_scaling[r_index]
                            self.cache_ada[h_index, r_index] = scaling
                            
                    # Clear GPU memory periodically
                    if h_index % 1000 == 0:
                        torch.cuda.empty_cache()

                # Save computed values
                torch.save(self.cache_ada, cache_path)
                logger.info(f"Saved computed adaptive values to {cache_path}")
                
            except Exception as e:
                raise RuntimeError(f"Failed to compute cache: {str(e)}")

        # Ensure cache is on correct device
        self.cache_ada = self.cache_ada.to(self.device)

    def forward(self, batch: Batch, is_joint: bool = False) -> torch.Tensor:
        """Forward pass of the neural symbolic solver.
        
        This method processes a batch of queries and returns fuzzy truth values for
        free variables in the queries.

        Args:
            batch: A batch of query graphs
            is_marginal: Whether to compute marginal probabilities

        Returns:
            Tensor containing fuzzy truth values for free variables

        Raises:
            RuntimeError: If query graph processing fails
        """
        results, logs = {}, {}
        if True:
            # Convert batch to query graph
            qg = ConjQueryGraph(batch)
            
            # Cut domain and cache values
            self.cut_domain_K(qg)
            if self.cache:
                self.cache_adaptive_values(self.kg_name, is_cached=self.cache)

            # Process each free node
            nodef2scores = {}
            for id_node, node_attr in enumerate(qg.node_index):
                if node_attr != 2:  # Skip non-free nodes
                    continue
                    
                # Create marginal query graph
                marginal_qg = copy.deepcopy(qg)
                f2e = marginal_qg.transform_f2e([id_node])
                marginal_qg.var_assign[id_node] = marginal_qg.var_domain[id_node]['ranking2entity']
                
                # Get scores for free node
                nodef2scores[id_node] = self.infer_EFO1_NLISA(marginal_qg, id_node)
            marginal_log = self.comput_marginal_joint_log(batch, nodef2scores, qg)
            margical_values = torch.stack([nodef2scores[node] for node in qg.get_cur_nodes(2)], dim=1)
            results['margical_values'] = margical_values
            results['var_domain'] = {qg.node2name[id_node]: domain for id_node, domain in qg.var_domain.items()}

            if is_joint:
                # Compute joint indices and values
                joint_index_list, joint_values_list, joint_log = self.infer_EFOK(batch, qg, nodef2scores)
                results['joint_values'] = joint_values_list
                results['joint_indices'] = joint_index_list



            
            return results, logs

        # except Exception as e:
        #     raise RuntimeError(f"Forward pass failed: {str(e)}")

    def scaling_s_tail_prob(
        self,
        id_cur_edge: int,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        qg: ConjQueryGraph,
        batch_logits: torch.Tensor
    ) -> torch.Tensor:
        """Scale tail probabilities for single nodes.
        
        Args:
            edge_index: Edge indices tensor
            edge_attr: Edge attributes tensor  
            qg: Query graph
            batch_logits: Raw logits tensor

        Returns:
            Scaled probability tensor
        """
        if self.cache:
            h_ids = qg.node_attr[:, edge_index[0]]
            r_ids = edge_attr[:, 0]
            
            # Get cached scaling factors
            scalings = self.cache_ada[h_ids, r_ids]
            scaled_scores = torch.exp(batch_logits - scalings.unsqueeze(-1))
            clamp_scores = torch.clamp(scaled_scores, 0, 1)
            
            # Set observed edges to 1
            for i, h_index in enumerate(h_ids):
                r_index = r_ids[i]
                observed_t_list = self.kg.hr2t[(h_index.item(), r_index.item())]
                
                if qg.node_index[edge_index[1]].item() == 1:
                    domain_list = qg.var_domain[edge_index[1].item()]['ranking2entity'][i].tolist()
                    node_id = edge_index[1].item()
                else:
                    sub_id, node_id = qg.find_sub_id(1, id_cur_edge)
                    if sub_id >= 0:
                        domain_list = qg.var_assign[edge_index[1].item()][i,sub_id,:].tolist()
                    else:
                        domain_list = qg.var_assign[edge_index[1].item()][i].tolist()
                    
                selected_t_set = set(observed_t_list).intersection(set(domain_list))
                if len(selected_t_set) > 0:
                    id_rank = qg.var_domain[node_id]['entity2ranking'][i][list(selected_t_set)]
                    clamp_scores[i][id_rank] = 1

            return clamp_scores
            
        # Non-cached version
        to_scale = batch_logits.clone()
        for i in range(batch_logits.shape[0]):
            h_index = self.formula.term_grounded_entity_id_dict[atomic.head.name][i]
            r_index = self.formula.pred_grounded_relation_id_dict[atomic.relation][i]
            observed_t_list = observed_kg.hr2t[(h_index, r_index)]
            
            if 'e' in atomic.tail.name:
                domain_list = var_domain[atomic.tail.name]['ranking2entity'][i].tolist()
            else:
                domain_list = var_assign[atomic.tail.name][i].tolist()
                
            selected_t_set = set(observed_t_list).intersection(set(domain_list))
            id_rank = var_domain[atomic.tail.name]['entity2ranking'][i][list(selected_t_set)]
            
            to_do = torch.log(torch.exp(batch_logits[i][id_rank]).min()) if len(selected_t_set) else torch.logsumexp(batch_logits[i],-1)
            scaled_tail_pro = torch.exp((batch_logits[i] - to_do) / 1)
            clamp_batch_prob = torch.clamp(scaled_tail_pro, 0, 1)
            clamp_batch_prob[id_rank] = 1
            to_scale[i] = clamp_batch_prob

        return to_scale

    def scaling_v_tail_prob(
        self,
        id_cur_edge: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        qg: ConjQueryGraph,
        batch_logits: torch.Tensor
    ) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
        """Scale tail probabilities for variable nodes.
        
        Args:
            edge_index: Edge indices tensor
            edge_attr: Edge attributes tensor
            qg: Query graph
            batch_logits: Raw logits tensor

        Returns:
            Tuple of (scaling factors tensor or None, scaled probability tensor)
        """
        # Get domain list based on node type
        if qg.node_index[edge_index[1].item()] == 1:
            v_domain_list = qg.var_domain[edge_index[1].item()]['ranking2entity'].tolist()
        else:
            v_domain_list = qg.var_assign[edge_index[1].item()].tolist()

        if self.cache:
            if edge_index[0].item() in qg.var_domain:
                h_ids = qg.var_domain[edge_index[0].item()]['ranking2entity']

            else:
                sub_id, node_id = qg.find_sub_id(0, id_cur_edge)
                if sub_id >= 0:
                    h_ids = qg.var_assign[edge_index[0].item()][:, sub_id, :]
                else:
                    h_ids = qg.var_assign[edge_index[0].item()]

            r_ids = edge_attr[:, 0].unsqueeze(-1).repeat(1, h_ids.shape[1]).to(h_ids.device)
            
            # Get cached scaling factors
            scalings = self.cache_ada[h_ids.reshape(-1), r_ids.reshape(-1)].reshape(h_ids.shape)

            if batch_logits.shape == scalings.shape:
                scaled_scores = torch.exp(batch_logits - scalings)
            else:
                scaled_scores = torch.exp(batch_logits - scalings.unsqueeze(-1))

            clamp_scores = torch.clamp(scaled_scores, 0, 1)
            
            return scalings, clamp_scores

        # Non-cached version
        to_do = torch.logsumexp(batch_logits, -1)
        batch_hs = var_domain[atomic.head.name]['ranking2entity'].tolist()
        
        for i, hs in enumerate(batch_hs):
            for j, h in enumerate(hs):
                r = self.formula.pred_grounded_relation_id_dict[atomic.relation][i]
                observed_t_list = observed_kg.hr2t[(h, r)]
                
                if not observed_t_list:
                    continue
                    
                domain_list = v_domain_list[i]
                selected_t_set = set(observed_t_list).intersection(set(domain_list))
                
                if not selected_t_set:
                    continue
                    
                id_rank = var_domain[atomic.tail.name]['entity2ranking'][i][list(selected_t_set)]
                to_do[i][j] = torch.log(torch.exp(batch_logits[i][j][id_rank]).mean())
                
        to_scale_score = torch.exp((batch_logits - to_do.unsqueeze(-1)) / 1)
        clamp_batch_prob = torch.clamp(to_scale_score, 0, 1)

        return None, clamp_batch_prob

    def get_node_embedding(self, qg: ConjQueryGraph, id_ht: int, id_cur_edge) -> torch.Tensor:
        """Get embedding for a node in the query graph.
        
        Args:
            qg: Query graph
            id_node: Node ID

        Returns:
            Node embedding tensor

        Raises:
            NotImplementedError: For unsupported node types
        """
        id_node = qg.edge_index[id_ht, id_cur_edge].item()
        node_attr = qg.node_index[id_node].item()
        if node_attr == 0:
            cur_edge_index = qg.edge_index[:, id_cur_edge]
            return self.ex_nbp.get_entity_emb(qg.node_attr[:, cur_edge_index[id_ht]]) 
        elif node_attr == 1:
             return self.ex_nbp.get_entity_emb(qg.var_domain[id_node]['ranking2entity'])
        elif node_attr == 2:
            sub_id, node_id = qg.find_sub_id(id_ht, id_cur_edge) 
            if sub_id < 0:
                return self.ex_nbp.get_entity_emb(qg.var_assign[id_node]) # qg.var_assign[id_node] (B, d)
            else:
                return self.ex_nbp.get_entity_emb(qg.var_assign[id_node][:, sub_id]) # qg.var_assign[id_node] (B, len_merged_nodes, d)
        else:
            raise NotImplementedError(f"Embeddings not supported for node type {qg.c[id_node].item()}")


    def remove_constant_nodes(
        self,
        constant_nodes: torch.Tensor,
        qg: ConjQueryGraph,
        node2fuzzy_vec: Dict[int, torch.Tensor],
        tnorm: ProductTNorm
    ) -> Tuple[ConjQueryGraph, Dict[int, torch.Tensor]]:
        """Remove constant nodes from the query graph.
        
        Args:
            constant_nodes: Tensor of constant node indices
            qg: Query graph
            node2fuzzy_vec: Dictionary mapping node IDs to fuzzy vectors
            tnorm: T-norm operator for fuzzy logic operations

        Returns:
            Updated query graph and node2fuzzy_vec dictionary
        """
        constant_nodes = set(constant_nodes.tolist())
        ids_selected_edge = [
            id_edge for id_edge in range(qg.edge_index.shape[1])
            if qg.preserved_edges[id_edge] and (constant_nodes.intersection(qg.edge_index[:,id_edge].tolist()))
        ]

        for id_selected_edge in ids_selected_edge[: len(ids_selected_edge) // 2]:
            cur_edge_index = qg.edge_index[:, id_selected_edge]
            cur_edge_attr = qg.edge_attr[:, id_selected_edge, :]
            is_inv = qg.node_index[cur_edge_index[1]].item() == 0             
            # Get embeddings
            rel_emb = self.ex_nbp.get_relation_emb(cur_edge_attr[:, 0], is_inv) # (B,d), where (1,d) if B = 1

            head_emb = self.get_node_embedding(qg, 0, id_selected_edge)
            tail_emb = self.get_node_embedding(qg, 1, id_selected_edge)
                # Compute scores
            estimated_tail_emb = self.ex_nbp.estimate_tail_emb(head_emb, rel_emb)
            logits = batch_matmul(tail_emb, estimated_tail_emb.unsqueeze(-1)).squeeze()
            
            # Handle batch size 1 case
            if len(logits.shape) == 1:
                logits = logits.unsqueeze(0)
                
            batch_scores = self.scaling_s_tail_prob(id_selected_edge, cur_edge_index, cur_edge_attr, qg, logits)
            
            if qg.node_index[cur_edge_index[0]].item() == 0:
                update_node = cur_edge_index[1].item()
            else:
                update_node = cur_edge_index[0].item()

            
            if torch.all(cur_edge_attr[:,1]).item():
                batch_scores = 1 - batch_scores
                
            node2fuzzy_vec[update_node] = tnorm.conjunction(node2fuzzy_vec[update_node], batch_scores)
            
            # Remove processed edges
            ids_removed = torch.tensor([id_selected_edge, id_selected_edge+qg.edge_index.shape[1] // 2])
            qg.preserved_edges[ids_removed] = False
            # indicator_preserved = torch.ones(qg.edge_index.shape[1], dtype=torch.bool)
            # indicator_preserved[ids_removed] = False
            # qg.edge_index = qg.edge_index[:, indicator_preserved]
            # qg.edge_attr = qg.edge_attr[:, indicator_preserved, :]
            
        return qg, node2fuzzy_vec
    
    def remove_loop_edges(self, id_loop_edges, qg, node2fuzzy_vec, tnorm):
        for id_loop_edge in id_loop_edges[: len(id_loop_edges) // 2]:
            cur_edge_index = qg.edge_index[:, id_loop_edge]
            cur_edge_attr = qg.edge_attr[:, id_loop_edge, :]
            loop_node = cur_edge_index[0].item()

            rel_emb = self.ex_nbp.get_relation_emb(cur_edge_attr[:, 0]) # is_inv is not necessary
            head_emb = self.get_node_embedding(qg, 0, id_loop_edge)
            tail_emb = self.get_node_embedding(qg, 1, id_loop_edge)
            emb_t = self.ex_nbp.estimate_tail_emb(head_emb, rel_emb.unsqueeze(-2))
            logits = self.ex_nbp.entity_pair_scoring(emb_t, tail_emb)
            _, atomic_truth_values = self.scaling_v_tail_prob(id_loop_edge, cur_edge_index, cur_edge_attr, qg, logits)

            #Update fuzzy vectors
            node2fuzzy_vec[loop_node] = tnorm.conjunction(node2fuzzy_vec[loop_node], atomic_truth_values)

            # Remove processed edges
            ids_removed = torch.stack([id_loop_edge, id_loop_edge + qg.edge_index.shape[1] // 2], -1)
            qg.preserved_edges[ids_removed] = False

        return qg, node2fuzzy_vec

    def remove_leaf_node(
        self,
        qg: ConjQueryGraph,
        leaf_node: int,
        adjacency_node: int,
        node2fuzzy_vec: Dict[int, torch.Tensor],
        tnorm: ProductTNorm
    ) -> Tuple[ConjQueryGraph, Dict[int, torch.Tensor]]:
        """Remove a leaf node from the query graph.
        
        Args:
            qg: Query graph
            leaf_node: ID of leaf node to remove
            adjacency_node: ID of node adjacent to leaf node
            node2fuzzy_vec: Dictionary mapping node IDs to fuzzy vectors
            tnorm: T-norm operator for fuzzy logic operations

        Returns:
            Updated query graph and node2fuzzy_vec dictionary
        """
        # Find edges connecting leaf and adjacency nodes
        ids_selected_edge = [
            id_edge for id_edge in range(qg.edge_index.shape[1])
            if qg.preserved_edges[id_edge] and  set(qg.edge_index[:, id_edge].tolist()) == {leaf_node, adjacency_node}
        ]

        batch_truth_values_list = []
        for id_selected_edge in ids_selected_edge[: len(ids_selected_edge) // 2]:
            # Get edge data
            cur_edge_index = qg.edge_index[:, id_selected_edge]
            cur_edge_attr = qg.edge_attr[:, id_selected_edge, :]
            is_inv = cur_edge_index[1].item() == leaf_node
            
            # Get embeddings
            rel_emb = self.ex_nbp.get_relation_emb(cur_edge_attr[:, 0], is_inv)
            head_emb = self.get_node_embedding(qg, 0, id_selected_edge)
            tail_emb = self.get_node_embedding(qg, 1, id_selected_edge)
            
            # Compute truth values
            emb_t = self.ex_nbp.estimate_tail_emb(head_emb, rel_emb.unsqueeze(-2))
            logits = torch.bmm(emb_t, tail_emb.transpose(-1,-2))
            _, atomic_truth_values = self.scaling_v_tail_prob(id_selected_edge, cur_edge_index, cur_edge_attr, qg, logits)
            
            if leaf_node == cur_edge_index[1]:
                atomic_truth_values = atomic_truth_values.transpose(-1,-2)
                
            if torch.all(cur_edge_attr[:, 1]).item():
                atomic_truth_values = 1 - atomic_truth_values
                
            batch_truth_values_list.append(atomic_truth_values)

            # Remove processed edges
            ids_removed = torch.tensor([id_selected_edge, id_selected_edge+qg.edge_index.shape[1] // 2])
            qg.preserved_edges[ids_removed] = False

            # indicator_preserved = torch.ones(qg.edge_index.shape[1], dtype=torch.bool)
            # indicator_preserved[ids_removed] = False
            # qg.edge_index = qg.edge_index[:, indicator_preserved]
            # qg.edge_attr = qg.edge_attr[:, indicator_preserved, :]

        # Update fuzzy vectors
        batch_truth_values = tnorm_scorelist(batch_truth_values_list, tnorm.conjunction)
        batch_truth_values = torch.max(
            tnorm.conjunction(batch_truth_values, node2fuzzy_vec[leaf_node].unsqueeze(-1)),
            dim=-2
        )[0]
        node2fuzzy_vec[adjacency_node] = tnorm.conjunction(node2fuzzy_vec[adjacency_node], batch_truth_values)
        
        return qg, node2fuzzy_vec

    def approximated_search(
        self,
        qg: ConjQueryGraph,
        node2fuzzy_vec: Dict[int, torch.Tensor],
        tnorm: ProductTNorm,
        target_free_node:int
    ) -> Tuple[ConjQueryGraph, Dict[int, torch.Tensor]]:
        """Perform approximated search over the query graph.
        
        Args:
            qg: Query graph
            node2fuzzy_vec: Dictionary mapping node IDs to fuzzy vectors
            tnorm: T-norm operator for fuzzy logic operations

        Returns:
            Updated query graph and node2fuzzy_vec dictionary
        """
        # Get free node and ordering
        ordering_e = qg.get_ordering4f(target_free_node)
        edges2truth_values = {}

        # Process each node in order
        for id_node_e in ordering_e:
            # Find connected edges
            indicator = torch.logical_or(
                id_node_e == qg.edge_index[0,:],
                id_node_e == qg.edge_index[1,:]
            )
            id_cur_edges = torch.nonzero(torch.logical_and(indicator, qg.preserved_edges), as_tuple=True)[0]
            cur_node_truth_values_list = []
            
            # Process each edge
            for id_cur_edge in id_cur_edges[:len(id_cur_edges) // 2].tolist():
                # Get edge data
                connected_node = (qg.edge_index[1][id_cur_edge].item() 
                                if qg.edge_index[0][id_cur_edge].item() == id_node_e 
                                else qg.edge_index[0][id_cur_edge].item())
                cur_edge_index = qg.edge_index[:, id_cur_edge]
                cur_edge_attr = qg.edge_attr[:, id_cur_edge, :]
                is_inv = cur_edge_index[1].item() == id_node_e
                
                # Get embeddings
                rel_emb = self.ex_nbp.get_relation_emb(cur_edge_attr[:, 0], is_inv)
                head_emb = self.get_node_embedding(qg, 0, id_cur_edge)
                tail_emb = self.get_node_embedding(qg, 1, id_cur_edge)
                

                # head_emb = self.ex_nbp.get_entity_emb(qg.var_domain[id_node_e]['ranking2entity'])
                # if connected_node in qg.var_assign:
                #     tail_emb = self.ex_nbp.get_entity_emb(qg.var_assign[connected_node])
                # else:
                #     tail_emb = self.ex_nbp.get_entity_emb(qg.var_domain[connected_node]['ranking2entity'])
                    
                # Compute truth values
                emb_t = self.ex_nbp.estimate_tail_emb(head_emb, rel_emb.unsqueeze(-2))
                logits = torch.bmm(emb_t, tail_emb.transpose(-1,-2))
                _, atomic_truth_values = self.scaling_v_tail_prob(id_cur_edge, cur_edge_index, cur_edge_attr, qg, logits)
                
                # Cache truth values
                if is_inv:
                    edges2truth_values[id_cur_edge] = atomic_truth_values.transpose(-1,-2)
                else:
                    edges2truth_values[id_cur_edge] = atomic_truth_values
                    
                # Update truth values for unassigned nodes
                if connected_node not in qg.var_assign:
                    atomic_truth_values = tnorm.conjunction(
                        atomic_truth_values,
                        node2fuzzy_vec[connected_node].unsqueeze(-1)
                    )
                    atomic_truth_values, _ = torch.max(atomic_truth_values, dim=-1, keepdim=True)

                # Handle negation
                if torch.all(cur_edge_attr[:,1]).item():
                    atomic_truth_values = 1 - atomic_truth_values
                    
                cur_node_truth_values_list.append(atomic_truth_values)

            # Combine truth values and get top-k
            batch_truth_values = tnorm_scorelist(cur_node_truth_values_list, tnorm.conjunction)
            topk_scores, topk_indices = torch.topk(batch_truth_values, k=1, dim=-2)
            squeezed_topk_indices = topk_indices.squeeze(-2)
            
            # Update fuzzy vectors
            node2fuzzy_vec[id_node_e] = torch.gather(
                node2fuzzy_vec[id_node_e],
                dim=-1,
                index=squeezed_topk_indices
            )
            
            # Update truth values for edges
            for id_cur_edge in id_cur_edges[:len(id_cur_edges) // 2].tolist():
                head, tail = qg.edge_index[:, id_cur_edge].tolist()
                connected_node = tail if head == id_node_e else head
                dim = -1 if tail == id_node_e else -2
                
                if connected_node in qg.var_assign:
                    edges2truth_values[id_cur_edge] = torch.gather(
                        edges2truth_values[id_cur_edge],
                        dim=dim,
                        index=squeezed_topk_indices.unsqueeze(dim)
                    ).squeeze()
                else:#TODO:Fix this bug!
                    assigned_indices = squeezed_topk_indices.unsqueeze(dim).expand(
                        edges2truth_values[id_cur_edge].shape
                    )
                    edges2truth_values[id_cur_edge] = torch.gather(
                        edges2truth_values[id_cur_edge],
                        dim=dim,
                        index=assigned_indices
                    )
                    
            # Update variable assignments
            batch_assigned_entity = torch.gather(
                qg.var_domain[id_node_e]['ranking2entity'],
                dim=1,
                index=squeezed_topk_indices
            )
            qg.var_assign[id_node_e] = batch_assigned_entity.clone()
            
        # Combine remaining edges and fuzzy vectors
        id_remain_edges = torch.nonzero(qg.preserved_edges[:len(qg.preserved_edges)//2], as_tuple=True)[0].tolist()
        
        # Update fuzzy vectors for free node
        for node in ordering_e:
            node2fuzzy_vec[target_free_node] = tnorm.conjunction(
                node2fuzzy_vec[node],
                node2fuzzy_vec[target_free_node]
            )

        # Update fuzzy vectors with remaining edge truth values
        for id_edge in id_remain_edges:
            edge_truth_values = (
                1 - edges2truth_values[id_edge]
                if torch.all(qg.edge_attr[:, id_edge, 1]).item()
                else edges2truth_values[id_edge]
            )
            node2fuzzy_vec[target_free_node] = tnorm.conjunction(
                edge_truth_values,
                node2fuzzy_vec[target_free_node]
            )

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
                node2fuzzy_vec[id_node] = torch.ones(qg.var_domain[id_node]['ranking2entity'].shape, device=self.device)
            elif node_atrr == 2 and id_node == target_free_node:
                if len(qg.var_assign[id_node].shape) > 2:
                    B, k, d = qg.var_assign[id_node].shape
                    node2fuzzy_vec[id_node] = torch.ones((B, d), device=self.device) 
                else:
                    node2fuzzy_vec[id_node] = torch.ones(qg.var_assign[id_node].shape, device=self.device) 
   

        emb_dict, score_dict = defaultdict(list), {}
        constant_nodes = torch.nonzero(qg.node_index == 0, as_tuple=True)[0]
        qg, node2fuzzy_vec = self.remove_constant_nodes(constant_nodes, qg, node2fuzzy_vec, tnorm)

        #TODO: remove self-loop edges
        id_loop_edges = torch.nonzero(qg.edge_index[0] == qg.edge_index[1] , as_tuple=True)[0]
        if len(id_loop_edges) > 0:
            self.remove_loop_edges(id_loop_edges, qg, node2fuzzy_vec, tnorm)

        while qg.find_leaf_node():
            # leaf_node_e = [leaf_node for leaf_node in qg.leaf_nodes if qg.node_index[leaf_node] == 1]
            # leaf_node_f = [leaf_node for leaf_node in qg.leaf_nodes if qg.node_index[leaf_node] == 2]
            # if len(leaf_node_e) > 0:
            #     cur_leaf_node, adjacency_node = leaf_node_e[0], list(qg.leaf_nodes[leaf_node_e[0]])[0]
            # else: #TODO
            #     raise NotImplementedError
            cur_leaf_node = [leaf_node for leaf_node in qg.leaf_nodes][0]
            adjacency_node = list(qg.leaf_nodes[cur_leaf_node])[0]
            qg, node2fuzzy_vec = self.remove_leaf_node(qg, cur_leaf_node, adjacency_node, node2fuzzy_vec, tnorm)
            if cur_leaf_node == target_free_node:
                target_free_node = adjacency_node
                qg.node_index[target_free_node] = 2
                qg.var_assign[target_free_node] = qg.var_domain[target_free_node]['ranking2entity']
        if qg.preserved_edges.sum().item() > 0:
            qg, node2fuzzy_vec =self.approximated_search(qg, node2fuzzy_vec, tnorm, target_free_node)

        f_out = node2fuzzy_vec[target_free_node]
        return f_out

    def construt_joint_indices(self, B_i, qg, selected_fs, cur_nodef2values):
        class LimitUpperBound:
            def __init__(self, max_number, min_number):
                self.max_number = max_number
                self.min_number = min_number

            def __call__(self, number):
                return max(min(number, self.max_number), self.min_number)
        joint_domain_size = len(selected_fs) * self.domain_size_y
        name_merged_node = '_'.join(selected_fs)
        id_f1, id_f2 = [qg.name2node[name_f] for name_f in selected_fs]

        count_eps = 1e-3

        count_f1, count_f2 = cur_nodef2values[id_f1].sum().item() + count_eps, cur_nodef2values[id_f2].sum().item() + count_eps
        limit_upper_bound = LimitUpperBound(cur_nodef2values[id_f1].shape[-1], 2)

        scale = joint_domain_size / ( count_f1 * count_f2)

        number_floor_f1 =  limit_upper_bound(math.floor(math.sqrt(scale) * count_f1))
        number_floor_f2 = limit_upper_bound(math.floor(math.sqrt(scale) * count_f2))
        number_ceil_f1 = limit_upper_bound(math.ceil(math.sqrt(scale) * count_f1))
        number_ceil_f2 = limit_upper_bound(math.ceil(math.sqrt(scale) * count_f2))

        f1_scores, f1_ids = torch.topk(cur_nodef2values[id_f1],  number_ceil_f1)
        f2_scores, f2_ids = torch.topk(cur_nodef2values[id_f2], number_ceil_f2)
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
        f_indices_origin = torch.gather(qg.var_domain[id_f1]['ranking2entity'][0], 0, f_indices[:, 0]), torch.gather(qg.var_domain[id_f2]['ranking2entity'][0], 0, f_indices[:, 1]) 

        joint_indices = torch.stack(f_indices_origin, dim=0)

        del cur_nodef2values[id_f1]
        del cur_nodef2values[id_f2]
        return name_merged_node, joint_indices

    def update_joint_indices(self, B_i, qg, id_merged_node, marginal_qg_i, cur_nodef2values):
        name_merged_node = marginal_qg_i.node2name[id_merged_node]
        joint_domain_size = self.domain_size_y * (len(name_merged_node.split('_')) + 1)
        remaining_node2couting = {node: scores.sum(-1) + 1e-3 for node, scores in cur_nodef2values.items() if marginal_qg_i.node2name[node] not in name_merged_node}
        sorted_remain_fs = sorted(remaining_node2couting, key=remaining_node2couting.get, reverse=False)
        append_id_node = sorted_remain_fs[0]

        joint_F_list = name_merged_node.split('_')
        joint_F_list.append(marginal_qg_i.cache['node2name'][append_id_node])
        indices_f = np.argsort(joint_F_list)
        new_joint_node_F = '_'.join(sorted(joint_F_list))

        append_counting, joint_counting = remaining_node2couting[append_id_node], cur_nodef2values[id_merged_node].sum() + 1e-3
        scale = joint_domain_size / (append_counting * joint_counting)

        joint_number = max(min(math.floor(math.sqrt(scale) * joint_counting), marginal_qg_i.var_assign[id_merged_node].shape[-1]), 2)
        append_number =  max(min(math.floor(math.sqrt(scale) * append_counting), cur_nodef2values[append_id_node].shape[-1]), 2)

        joint_ceil_number = max(min(math.ceil(math.sqrt(scale) * joint_counting), marginal_qg_i.var_assign[id_merged_node].shape[-1]), 2)
        append_ceil_number =  max(min(math.ceil(math.sqrt(scale) * append_counting), cur_nodef2values[append_id_node].shape[-1]), 2)

        joint_scores, joint_indices_ids = torch.topk(cur_nodef2values[id_merged_node],  joint_ceil_number)
        selected_joint_indices  = marginal_qg_i.var_assign[id_merged_node][0].transpose(-1, -2)[joint_indices_ids, :]
        f1_indexs = joint_indices_ids.tolist()

        append_f_scores, append_f_domain_ids = torch.topk(cur_nodef2values[append_id_node],  append_ceil_number)
        append_f_ids = torch.gather(marginal_qg_i.var_domain[append_id_node]['ranking2entity'][0], 0, append_f_domain_ids)
        append_f_indexs = append_f_ids.tolist()

        augmented_joint_indices = selected_joint_indices.repeat(append_ceil_number, 1)[:joint_domain_size, :]
        augmented_append_f_ids = append_f_ids.repeat(joint_ceil_number)[:joint_domain_size]

        # updated_joint_indices = torch.cat([augmented_joint_indices, augmented_append_f_ids.unsqueeze(-1)], dim=-1).transpose(-1,-2)
        chunked_old_joint_indices = torch.chunk(augmented_joint_indices, chunks = augmented_joint_indices.shape[-1], dim=1)
        updated_joint_indices_list = []
        for f_node in new_joint_node_F.split('_'):
            if f_node == marginal_qg_i.cache['node2name'][append_id_node]:
                updated_joint_indices_list.append(augmented_append_f_ids.unsqueeze(-1))
            else:
                indice_id = name_merged_node.split('_').index(f_node)
                updated_joint_indices_list.append(chunked_old_joint_indices[indice_id])
        updated_joint_indices = torch.cat(updated_joint_indices_list, dim=-1).transpose(-1,-2)


        return new_joint_node_F, updated_joint_indices


    def infer_EFOK(self, batch,  qg, nodef2scores):
        # joint solve EFOK query. first deterimne the joint domains and judge the joint ranking.

        marginal_f_values = torch.stack(list(nodef2scores.values()), dim=-2)
        joint_log = defaultdict(float)
        joint_indices_list, joint_values_list = [], []
        for B_i in range(qg.batch_size):
            cur_nodef2values = {cur_node:values[B_i] for cur_node, values in nodef2scores.items()}
            qg_i = copy.deepcopy(qg)
            for var_id in qg_i.var_domain:
                qg_i.var_domain[var_id]['ranking2entity'] = qg_i.var_domain[var_id]['ranking2entity'][B_i].unsqueeze(0)
                qg_i.var_domain[var_id]['entity2ranking'] = qg_i.var_domain[var_id]['entity2ranking'][B_i].unsqueeze(0)
            qg_i.node_attr =qg.node_attr[B_i].unsqueeze(0)
            qg_i.edge_attr = qg.edge_attr[B_i].unsqueeze(0)
            # Select two nodes with the smallest product of marginal scores
            cout_product = torch.outer(marginal_f_values[B_i].sum(dim=-1), marginal_f_values[B_i].sum(dim=-1))
            cout_product.fill_diagonal_(float('inf'))            
            min_value = torch.min(cout_product)
            min_indices = torch.nonzero(cout_product == min_value)[0]
            selected_fs = [f'f{f_id+1}' for f_id in min_indices.tolist()]
            name_merged_node, joint_indices = self.construt_joint_indices(B_i, qg_i, selected_fs, cur_nodef2values)
            # Construt the new query graph
            qg_i.add_merged_node(name_merged_node, joint_indices)
            # joint indices for selected_f_sets

            for step in range(1, marginal_f_values.shape[1]):
                id_merged_node = qg_i.name2node[name_merged_node]
                marginal_qg_i = copy.deepcopy(qg_i)
                f2e = marginal_qg_i.transform_f2e([id_merged_node])
                joint_values = self.infer_EFO1_NLISA(marginal_qg_i, id_merged_node)

                cur_nodef2values[id_merged_node] = joint_values
                if step < marginal_f_values.shape[1] - 1:
                    name_merged_node, joint_indices = self.update_joint_indices(B_i, qg_i, id_merged_node, marginal_qg_i, cur_nodef2values)
                    # selected_f_sets = {int(fi[1:])-1 for fi in joint_node_F.split('_')}
                    # dummy_f_sets = set(range(scores_marginal_f.shape[1])).difference(selected_f_sets)
                    # pseudo_qg_f = copy.deepcopy(qg)
                    # dummy_f2target = pseudo_qg_f.dummy_f_sets(dummy_f_sets)
                    # cur_var_domain = copy.deepcopy(var_domain)
                    # for dummy_f, target in dummy_f2target.items():
                    #     cur_var_domain[target] = qg.var_domain[dummy_f]
                    #     del cur_var_domain[dummy_f]
                    qg_i.add_merged_node(name_merged_node, joint_indices)

            joint_indices_list.append(joint_indices)
            joint_values_list.append(joint_values)
            joint_log = self.compute_metrics(batch, B_i, name_merged_node, joint_indices, joint_values, joint_log)



        return joint_indices_list, joint_values_list, joint_log

    def eval_all_entity_scores():
        pass

    def train_loss():
        pass


    def compute_metrics(self, batch, B_i, joint_node_F, joint_indices, joint_values, joint_log):
        preidct_tuples = joint_indices.transpose(-1,-2).tolist()
        sorted_value, ranking2id = torch.sort(joint_values, descending=True)
        id2ranking = torch.argsort(ranking2id, dim=-1, descending=False)

        easy_answer_ranks = []
        answer_list = torch.cat([batch[1][B_i], batch[2][B_i]], dim=0)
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
        for joint_ans in batch[2][B_i]:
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

    def comput_marginal_joint_log(self, batch, nodef2scores, qg):

        def get_entity_tuple2id(B_i, ans_tuple, qg, id2rankd_fs):
            is_recall = True
            ids_tuple = []
            marginal_rank_tuple = []
            for i, ans in enumerate(ans_tuple):
                node_id = qg.name2node[f'f{i+1}']
                ans_id = qg.var_domain[node_id]['entity2ranking'][B_i][ans]
                B, size_domain = qg.var_domain[node_id]['ranking2entity'].shape
                if ans_id >= size_domain:
                    is_recall = False
                    break
                ids_tuple.append(ans_id.item())
                rank = id2rankd_fs[node_id][ans_id].item()
                marginal_rank_tuple.append(rank)
            return is_recall, ids_tuple, marginal_rank_tuple

        marginal_joint_logs = defaultdict(float)
        for B_i in range(len(batch[1])):
        # compute the joint log based on the marginal ranking.
            id2rankd_fs, rank2id_fs = {}, {}
            for node in nodef2scores:
                rank2id_fs[node] = torch.argsort(nodef2scores[node][B_i], descending=True) 
                id2rankd_fs[node] = torch.argsort(rank2id_fs[node], dim=-1, descending=False)

            # \hat R (f1^i, f2^j, f3^k) =   R (f1^i) + R(f2^j) + R(f3^k)
            # R = \frac{ (\hat R) * (\hat R + 1) }{2}

            easy_answer_ranks = []
            answer_list = torch.cat([batch[1][B_i], batch[2][B_i]], dim=0)
            for joint_easy_ans in answer_list:
                is_recall, ids_tuple, marginal_ranks_tuple = get_entity_tuple2id(B_i, joint_easy_ans, qg, id2rankd_fs)
                summed_rank = sum(marginal_ranks_tuple)
                if len(marginal_ranks_tuple) == 2:
                    estimated_joint_rank = (summed_rank * (summed_rank+1)) / 2
                elif len(marginal_ranks_tuple) == 3:
                    estimated_joint_rank = (summed_rank * (summed_rank+1) * (summed_rank+2)) / 6
                elif len(marginal_ranks_tuple) == 4:
                    estimated_joint_rank = (summed_rank * (summed_rank+1) * (summed_rank+2) * (summed_rank+3)) / 24
                if is_recall:
                    easy_answer_ranks.append(estimated_joint_rank)
                else:
                    estimated_joint_rank = 14505
            if len(easy_answer_ranks) > 0:
                easy_answer_rank_tensor = torch.tensor(easy_answer_ranks)

            hard_answer_ranks = []
            for joint_hard_ans in batch[2][B_i]:
                is_recall, ids_tuple, marginal_ranks_tuple = get_entity_tuple2id(B_i, joint_hard_ans, qg, id2rankd_fs)
                summed_rank = sum(marginal_ranks_tuple) 
                if len(marginal_ranks_tuple) == 2:
                    estimated_joint_rank = (summed_rank * (summed_rank+1)) / 2
                elif len(marginal_ranks_tuple) == 3:
                    estimated_joint_rank = (summed_rank * (summed_rank+1) * (summed_rank+2)) / 6

                if is_recall:
                    if len(easy_answer_rank_tensor) > 0:
                        estimated_joint_rank -= (estimated_joint_rank > easy_answer_rank_tensor).sum()
                        estimated_joint_rank = estimated_joint_rank.item()
                else:
                    import sys  
                    estimated_joint_rank = 14505
                hard_answer_ranks.append(estimated_joint_rank)
                # hard_answer_ranks.append(estimated_joint_rank)
            hard_answer_rank_tensor = torch.tensor(hard_answer_ranks) + 1 
            mrr = torch.mean((1 / hard_answer_rank_tensor).to(torch.float)).item()
            h1 = torch.mean((hard_answer_rank_tensor <= 1).to(torch.float)).item()
            h3 = torch.mean((hard_answer_rank_tensor <= 3).to(torch.float)).item()
            h10 = torch.mean((hard_answer_rank_tensor <= 10).to(torch.float)).item()
            marginal_joint_logs['mrr'] += mrr
            marginal_joint_logs['h1'] += h1
            marginal_joint_logs['h3'] += h3
            marginal_joint_logs['h10'] += h10
            marginal_joint_logs['num_queries'] += 1

        return marginal_joint_logs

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


