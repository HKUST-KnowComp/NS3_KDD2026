import torch
from torch import nn

from .abstract_kge import KnowledgeGraphEmbedding

class ScoreNet(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super(ScoreNet, self).__init__()
        self.fc_r = nn.Linear(2 * input_dim , hidden_dim)  # 输入为两个嵌入向量的拼接
        self.fc_e = nn.Linear(2 * input_dim , hidden_dim)  # 输入为两个嵌入向量的拼接


    def forward(self, rel_emb, ent_emb):
        # 将两个嵌入向量拼接
        x1 = F.relu(self.fc_r(rel_emb))
        x2 = F.relu(self.fc_e(ent_emb))
        score = x1 @ x2.T  # 输出分数
        return score
           
class ExComplEx(KnowledgeGraphEmbedding, nn.Module):
    def __init__(self,
                 num_entities: int,
                 num_relations: int,
                 embedding_dim: int,
                 scale: float = 1,
                 init_size: float = 1e-3, **kwargs):
        super(ExComplEx, self).__init__()

        self.num_entities = num_entities
        self.num_relations = num_relations
        self.embedding_dim = embedding_dim
        self.scale = scale
        self.sizes = (num_entities, num_relations, num_relations)
        self.embeddings = nn.ModuleList([
            nn.Embedding(s, 2 * self.embedding_dim, sparse=False)
            for s in self.sizes
        ])
        for i, num in enumerate(self.sizes):
            self.embeddings[i].weight.data *= init_size
        self.score_rt = ScoreNet(embedding_dim, 400)


    @property
    def entity_embedding(self):
        return self._entity_embedding.weight

    @property
    def relation_embedding(self):
        return self._relation_embedding.weight

    def emb_rel_score(self, rel_emb, ent_emb):
        rel = rel_emb[:, :self.embedding_dim], rel_emb[:, self.embedding_dim:]
        ent = ent_emb[:, :self.embedding_dim], ent_emb[:, self.embedding_dim:]
        score = (
                rel[0] @ ent[0].transpose(0, 1) +
                rel[1]  @ ent[1].transpose(0, 1)
            )
        return score
        
    def embedding_score(self, head_emb, rel_emb, tail_emb):
        # lhs = head_emb[..., :self.rank], head_emb[..., self.rank:]
        # rel = rel_emb[..., :self.rank],  rel_emb[..., self.rank:]
        # rhs = tail_emb[..., :self.rank], tail_emb[..., self.rank:]
        # return torch.sum(
        #     (lhs[0] * rel[0] - lhs[1] * rel[1]) * rhs[0] +
        #     (lhs[0] * rel[1] + lhs[1] * rel[0]) * rhs[1],
        #     dim=-1)
        est_tail = self.estimate_tail_emb(head_emb, rel_emb)
        return self.entity_pair_scoring(est_tail, tail_emb)

    def score2truth_value(self, score):
        return torch.sigmoid(score / self.scale)

    def estimate_tail_emb(self, head_emb, rel_emb):
        if len(rel_emb.shape) == 1:
            lhs = head_emb[ :self.embedding_dim], head_emb[ self.embedding_dim:]
            rel = rel_emb[ :self.embedding_dim], rel_emb[ self.embedding_dim:]
        if len(rel_emb.shape) == 2:
            lhs = head_emb[:, :self.embedding_dim], head_emb[:, self.embedding_dim:]
            rel = rel_emb[:, :self.embedding_dim], rel_emb[:, self.embedding_dim:]
        elif len(rel_emb.shape) == 3:
            lhs = head_emb[:,:, :self.embedding_dim], head_emb[:,:, self.embedding_dim:]
            rel = rel_emb[:,:, :self.embedding_dim], rel_emb[:,:, self.embedding_dim:]

        return torch.cat([
            lhs[0] * rel[0] - lhs[1] * rel[1],
            lhs[0] * rel[1] + lhs[1] * rel[0]
        ], -1)

    def estimate_head_emb(self, tail_emb, rel_emb):
        if len(rel_emb.shape) == 2:
            rhs = tail_emb[:, :self.embedding_dim], tail_emb[:, self.embedding_dim:]
            rel = rel_emb[:, :self.embedding_dim], -rel_emb[:, self.embedding_dim:]
        else:
            rhs = tail_emb[:,:, :self.embedding_dim], tail_emb[:,:, self.embedding_dim:]
            rel = rel_emb[:,:, :self.embedding_dim], -rel_emb[:,:, self.embedding_dim:]

        return torch.cat([
            rhs[0] * rel[0] - rhs[1] * rel[1],
            rhs[0] * rel[1] + rhs[1] * rel[0]
        ], -1)

    def reverse_estimate_head_emb(self, tail_emb, rel_emb):
        if len(rel_emb.shape) == 2:
            rhs = tail_emb[:, :self.embedding_dim], tail_emb[:, self.embedding_dim:]
            rel = rel_emb[:, :self.embedding_dim], -rel_emb[:, self.embedding_dim:]
        else:
            rhs = tail_emb[:,:, :self.embedding_dim], tail_emb[:,:, self.embedding_dim:]
            rel = rel_emb[:,:, :self.embedding_dim], -rel_emb[:,:, self.embedding_dim:]
        return torch.cat([
            rhs[0] * rel[0] + rhs[1] * rel[1],
            - rhs[0] * rel[1] + rhs[1] * rel[0]
        ], -1)


    def estiamte_rel_emb(self, head_emb, tail_emb):
        
        lhs = head_emb[:, :self.embedding_dim], head_emb[:, self.embedding_dim:]
        rhs = tail_emb[:, :self.embedding_dim], tail_emb[:, self.embedding_dim:]

        return torch.cat([
            lhs[0] * rhs[0] + lhs[1] * rhs[1],
            lhs[0] * rhs[1] - lhs[1] * rhs[0]
        ], 1)

    def get_ex_relation_emb(self, relation_id_or_tensor, inv=False):
        device = self.embeddings[0].weight.device
        # rel_id = torch.tensor(relation_id_or_tensor, device=device)
        rel_id = relation_id_or_tensor.to(device)
        if inv:
            pair_id = torch.div(rel_id, 2, rounding_mode='floor')
            origin_modulo_id = torch.remainder(rel_id, 2)
            inv_modulo_id_raw = origin_modulo_id + 1
            inv_modulo_id = torch.remainder(inv_modulo_id_raw, 2)
            rel_id = pair_id * 2 + inv_modulo_id

        return self.embeddings[2](rel_id)

    def get_relation_emb(self, relation_id_or_tensor, inv=False):
        device = self.embeddings[0].weight.device
        # rel_id = torch.tensor(relation_id_or_tensor, device=device)
        rel_id = relation_id_or_tensor.to(device)
        if inv:
            pair_id = torch.div(rel_id, 2, rounding_mode='floor')
            origin_modulo_id = torch.remainder(rel_id, 2)
            inv_modulo_id_raw = origin_modulo_id + 1
            inv_modulo_id = torch.remainder(inv_modulo_id_raw, 2)
            rel_id = pair_id * 2 + inv_modulo_id

        return self.embeddings[1](rel_id)

    def get_entity_emb(self, entity_id_or_tensor):
        device = self.embeddings[0].weight.device
        ent_id = entity_id_or_tensor.to(device)
        # ent_id = torch.tensor(entity_id_or_tensor, device=device)
        return self.embeddings[0](ent_id)

    def entity_pair_scoring(self, emb1, emb2):
        scores = torch.sum(emb1 * emb2, dim=-1)
        return scores

    def get_random_entity_embed(self, batch_size):
        device = self.embeddings[0].weight.device
        return torch.normal(0, 1e-3, (batch_size, self.embedding_dim * 2), device=device, requires_grad=True)

    def regularization(self, emb):
        r, i = emb[..., :self.embedding_dim], emb[..., self.embedding_dim:]
        norm_vec =  torch.sqrt(r ** 2 + i ** 2)
        reg = torch.sum(norm_vec ** 3, -1)
        return reg