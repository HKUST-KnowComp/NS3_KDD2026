import logging
from typing import Optional, List
from random import choice

from torch_geometric.nn import MessagePassing
from knovex.structure.kg.graph import KnowledgeGraph
from torch_geometric.data import Batch
import torch
from torch import nn
from torch.nn import functional as F


from knovex.structure.kg_embedding.abstract_kge import (
    KnowledgeGraphEmbedding as KGE,
)
from knovex.reasoner.abstract_reasoner import Reasoner
from knovex.layers.mlp import MLP

logger = logging.getLogger(__name__)

# Fuzzy Inference with Turth values (FIT)
# Make sure there exists relation matrices that are completed kg.


class NLISA(nn.Module, Reasoner):
    def __init__(
        self,
        dtype,
        device,
        kg = None,
        loss="softmax",
        **kwargs,
    ):
        super(NLISA, self).__init__()
        self.nbp: Optional[KGE] = None
        self.kg: Optional[KnowledgeGraph] = kg
        self.loss = loss

        self.device = device
        self.dtype = dtype



    def forward(self, batch: Batch):
        """
        Input pyg graph and output the fuzzy vectors of the free variables.
        """

        return free_var_emb

    def eval_all_entity_scores(self, batch: Batch):
        """
        Get the scores of all the entities.
        The score is defined in cosine similarity
        This function is intended for evaluation
        """
        femb = self.forward(batch).view(
            -1, 1, self.embedding_dim
        )  # [batch_size, embedding_dim]
        batch_size = 100
        begin = 0
        all_scores = []
        while begin < self.nbp.num_entities:
            end = min(begin + batch_size, self.nbp.num_entities)
            entity_ids = torch.arange(begin, end, device=femb.device)
            entity_embs = self.nbp.get_ent_emb(entity_ids).view(
                1, -1, self.embedding_dim
            )
            logger.debug(f"entity_embs: {entity_embs.size()}")
            logger.debug(f"femb: {femb.size()}")
            scores = F.cosine_similarity(femb, entity_embs, dim=2)
            all_scores.append(scores)
            begin = end

        scores = torch.cat(all_scores, dim=1)
        return scores

    def train_loss_nce(
        self,
        batch: Batch,
        answers: List[List[int]],
    ):
        """
        Compute the training loss.
        """
        femb = self.forward(batch)

        # get the one positive answer from all input answers
        pos_ans_tensor = (
            torch.tensor(
                [choice(answer_list) for answer_list in answers],
                device=femb.device,
            )
            .long()
            .view(-1)
        )

        # we sample the negative answers from the whole entity set
        neg_ans_tensor = torch.randint(
            0,
            self.nbp.num_entities,
            (1, self.negative_sample_size),
            device=femb.device,
        )

        # get the embeddings of the positive answers
        pos_emb = self.nbp.get_ent_emb(
            pos_ans_tensor
        )  # [batch_size, embedding_dim]
        neg_emb = self.nbp.get_ent_emb(
            neg_ans_tensor
        )  # [1, negative_sample_size, embedding_dim]

        # calculate the cosine similarity
        logging.debug(f"femb: {femb.size()}")
        logging.debug(f"pos_emb: {pos_emb.size()}")
        pos_scores = F.cosine_similarity(femb.squeeze(), pos_emb, dim=-1).view(
            -1, 1
        )  # [batch_size, 1]
        logging.debug(f"pos_scores: {pos_scores.size()}")

        logging.debug(f"neg_emb: {neg_emb.size()}")
        neg_scores = F.cosine_similarity(femb, neg_emb, dim=-1)

        all_scores = torch.cat([pos_scores, neg_scores], dim=1)

        logging.debug(f"neg_scores: {neg_scores.size()}")
        # calculate the loss
        loss = -pos_scores / self.T + torch.logsumexp(
            all_scores / self.T, dim=1
        )

        return loss.mean()

    def train_loss_softmax(self, batch: Batch, answers: List[List[int]]):
        """
        Compute the training loss.
        """
        fv_logits = self.eval_all_entity_scores(batch)

        boolean_target = torch.zeros_like(fv_logits)
        for i, t in enumerate(answers):
            boolean_target[i, t] = 1
        pred_pos = fv_logits * boolean_target
        max_n = torch.max(pred_pos, dim=-1)[0].unsqueeze(-1)
        loss = -F.log_softmax(fv_logits - max_n, dim=-1)[boolean_target.bool()]
        loss = loss.mean()
        return loss

    def train_loss(self, batch, answers):
        """
        Compute the training loss.
        """
        if self.loss == "nce":
            return self.train_loss_nce(batch, answers)
        elif self.loss == "softmax":
            return self.train_loss_softmax(batch, answers)
        else:
            raise ValueError(f"Unknown loss function: {self.loss}")
