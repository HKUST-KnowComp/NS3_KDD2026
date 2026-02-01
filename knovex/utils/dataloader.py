import json
import logging
import os
import copy
from typing import Dict, List, Tuple
from collections import defaultdict, OrderedDict
from torch.utils.data import DataLoader



import torch
from torch_geometric.data import Batch, Data
import tqdm


from knovex.language.efo_lang import EFOQuery, parse_lstr_to_lformula

logger = logging.getLogger(__name__)
formula2id = {'r1(s1,f1)': 0, '(r1(s1,e1))&(r2(e1,f1))': 1, '(r1(s1,e1))&((r2(e1,e2))&(r3(e2,f1)))': 2, '(r1(s1,f1))&(r2(s2,f1))': 3, '(r1(s1,f1))&((r2(s2,f1))&(r3(s3,f1)))': 4, '(r1(s1,e1))&((r2(s2,e1))&(r3(e1,f1)))': 5, '(r1(s1,e1))&((r2(e1,f1))&(r3(s2,f1)))': 6, '(r1(s1,f1))&(!(r2(s2,f1)))': 7, '((r1(s1,f1))&(r2(s2,f1)))&(!(r3(s3,f1)))': 8, '((r1(s1,e1))&(!(r2(s2,e1))))&(r3(e1,f1))': 9, '((r1(s1,e1))&(r2(e1,f1)))&(!(r3(s2,f1)))': 10, '(r1(s1,f1))|(r2(s2,f1))': 11, '((r1(s1,e1))&(r3(e1,f1)))|((r2(s2,e1))&(r3(e1,f1)))': 12, '((r1(s1,e1))&(!(r2(e1,f1))))&(r3(s2,f1))': 13, '(r1(s1,e1))&((r2(e1,f1))&(r3(e1,f1)))': 14, '(r1(s1,e1))&((r2(e1,f1))&(!(r3(e1,f1))))': 15, '(r1(s1,e1))&((r2(s2,e1))&((r3(e1,f1))&(r4(e1,f1))))': 16, '(r1(s1,e1))&((r2(e1,e2))&((r3(e1,e2))&(r4(e2,f1))))': 17, '(r1(s1,e1))&((r2(e1,e2))&((r3(e2,f1))&(r4(e2,f1))))': 18, '(r1(s1,f1))&(r2(e1,f1))': 19, '(r1(s1,f1))&((r2(s2,f1))&(r3(e1,f1)))': 20, '(r1(s1,e1))&((r2(s2,e2))&((r3(e1,e2))&((r4(e1,f1))&(r5(e2,f1)))))': 21, '(r1(s1,e1))&((r2(s2,e2))&((r3(e1,f1))&((r4(e1,f1))&((r5(e1,e2))&(r6(e2,f1))))))': 22}


class QAACollator_v2:
    def __init__(self, lstr):
        self.lstr = lstr

    def __call__(self, batch_input):
        query = EFOQuery.from_lstr(self.lstr)
        for q_inst_dict, easy_answer, hard_answer in batch_input:
                query.append_qaa_instance(
                    append_dict=q_inst_dict,
                    easy_answers=easy_answer,
                    hard_answers=hard_answer,
                )
        return query

class PyGAACollator:
    def __call__(
        self, batch_of_data: List[Tuple[List[Data], List[int], List[int]]]
    ) -> Tuple[Tuple[Batch], List[torch.Tensor], List[torch.Tensor]]:
        """
        This function is called by the DataLoader to collate a batch of data.
        batch_of_data is a list of tuples, where each tuple is in the format:
        (List[PyGData], List[int], List[int])

        Here we need to consider the DNF situation, where one query can have
        multiple conjunctive queries.

        The strategy here is that we externally ensure the number of conj
        queries to be consistent
        """
        # number of conjunctive queries this batch
        num_conj_query = len(batch_of_data[0][0])

        # get the list of PyGData objects
        pyg_data_list_by_conj_query = [[] for _ in range(num_conj_query)]
        easy_answer_list = []
        hard_answer_list = []
        for conj_query_list, easy_answer, hard_answer in batch_of_data:
            for i in range(num_conj_query):
                try:
                    pyg_data_list_by_conj_query[i].append(conj_query_list[i])
                except IndexError:
                    raise ValueError(
                        f"Number of conj queries in the batch is inconsistent."
                    )
            easy_answer_list.append(easy_answer)
            hard_answer_list.append(hard_answer)

        batch_by_conj_query = [
            Batch.from_data_list(pyg_data_list, follow_batch=["num_vars"])
            for pyg_data_list in pyg_data_list_by_conj_query
        ]

        return batch_by_conj_query, easy_answer_list, hard_answer_list


def get_inverse_relation_id(relation: torch.Tensor):
    """
    the inverse relation is defined by its ID
    2i and 2i+1 are a pair of relations that are inverse to each other

    Args:
        relation (tensor): the relation ID

    using bit operation on pytorch tensors
    """

    return torch.bitwise_xor(
        relation, torch.Tensor([1]).bool().to(relation.device)
    )


def add_inverse_edge(graph: Data):
    """
    Add the inverse edge to the graph
    """

    edge_index = torch.cat(
        [
            graph.edge_index,
            torch.stack([graph.edge_index[1], graph.edge_index[0]], dim=0),
        ],
        dim=1,
    )
    edge_attr = torch.cat(
        [
            graph.edge_attr,
            torch.stack(
                [
                    get_inverse_relation_id(graph.edge_attr[:, 0]),
                    graph.edge_attr[:, 1],
                ],
                dim=1,
            ),
        ],
        dim=0,
    )

    graph.edge_index = edge_index
    graph.edge_attr = edge_attr

    return graph


class PyGAACollator:
    def __call__(
        self, batch_of_data: List[Tuple[List[Data], List[int], List[int]]]
    ) -> Tuple[Tuple[Batch], List[torch.Tensor], List[torch.Tensor]]:
        """
        This function is called by the DataLoader to collate a batch of data.
        batch_of_data is a list of tuples, where each tuple is in the format:
        (List[PyGData], List[int], List[int])

        Here we need to consider the DNF situation, where one query can have
        multiple conjunctive queries.

        The strategy here is that we externally ensure the number of conj
        queries to be consistent
        """
        # number of conjunctive queries this batch
        num_conj_query = len(batch_of_data[0][0])

        # get the list of PyGData objects
        pyg_data_list_by_conj_query = [[] for _ in range(num_conj_query)]
        easy_answer_list = []
        hard_answer_list = []
        for conj_query_list, easy_answer, hard_answer in batch_of_data:
            for i in range(num_conj_query):
                try:
                    pyg_data_list_by_conj_query[i].append(conj_query_list[i])
                except IndexError:
                    raise ValueError(
                        "Number of conj queries in the batch is inconsistent."
                    )
            easy_answer_list.append(easy_answer)
            hard_answer_list.append(hard_answer)

        batch_by_conj_query = [
            Batch.from_data_list(pyg_data_list, follow_batch=["num_vars"])
            for pyg_data_list in pyg_data_list_by_conj_query
        ]

        return batch_by_conj_query, easy_answer_list, hard_answer_list


class PyGAADataset:
    """
    Here are qaa graphs are converted into batches.
    """
    def __init__(self, qaa_file, add_inverse_edge=True):
        self.add_inverse_edge = add_inverse_edge
        self.qaa_file = qaa_file

        with open(qaa_file, "rt") as f:
            qaa = json.load(f)
        # load the qaa data and convert them into different queries
        self._data_query_dict: Dict[str, EFOQuery] = {}
        for lstr, _qaa in tqdm.tqdm(qaa.items(), desc="Loading qaa data"):
            query = EFOQuery.from_lstr(lstr)
            for q_inst_dict, easy_answer, hard_answer in _qaa:
                query.append_qaa_instance(
                    append_dict=q_inst_dict,
                    easy_answers=easy_answer,
                    hard_answers=hard_answer,
                )
            self._data_query_dict[parse_lstr_to_lformula(lstr).lstr()] = query

    def get_datalist_by_lstr(
        self, lstr_list=[]
    ) -> List[Tuple[List[Data], List[int], List[int]]]:
        """
        Each element in a datalist is in the following format.
        (
            List[PyGData]: for multiple query graphs in DNF
            List: for easy answers,
            List: for hard answers
        )
        """
        if len(lstr_list) == 0:
            lstr_list = list(self._data_query_dict.keys())
        else:
            logger.info(f"Using the following lstrs: {lstr_list}")

        datalist = []
        for lstr in tqdm.tqdm(lstr_list, desc="Converting qaa data to PyG"):
            cache_file = self.qaa_file.replace(".json", f"_{lstr}.pt")
            # if there is a cache file.
            if False:
                logger.info(f"Loading cache file {cache_file}")
                datalist.extend(torch.load(cache_file))
                continue

            # if there is no cache file, we need to convert the data
            query = self._data_query_dict[lstr]
            pyg_graph_list = (
                query.get_pyg_graph_list_by_sub_conjunctive_queries()
            )
            easy_answer_list = query.easy_answer_list
            hard_answer_list = query.hard_answer_list
            ans_key = '_'.join(sorted(query.free_variable_dict.keys()))
            lstr_datalist = []
            for i, (easy_answer, hard_answer) in enumerate(
                zip(easy_answer_list, hard_answer_list)
            ):
                conj_pyg_list = [
                    add_inverse_edge(g[i]) if self.add_inverse_edge else g[i]
                    for g in pyg_graph_list
                ]

                _easy_answer = torch.tensor(easy_answer[ans_key], dtype=torch.long)
                if ans_key in hard_answer:
                    _hard_answer = torch.tensor(hard_answer[ans_key], dtype=torch.long)
                else:
                    _hard_answer = []

                lstr_datalist.append((conj_pyg_list, _easy_answer, _hard_answer))

            torch.save(lstr_datalist, cache_file)
            logger.info(f"Saving cache file {cache_file}")

            datalist.extend(lstr_datalist)
        return datalist

class QueryAnsweringSeqDataLoader_v2:
    def __init__(self, qaafile, target_lstr=None, size_limit=None, **dataloader_kwargs) -> None:
        self.dataloader_kwargs = dataloader_kwargs

        with open(qaafile, 'rt') as f:
            self.lstr_qaa = json.load(f)

        self.lstr_iterator = {}
        for lstr, qaa in self.lstr_qaa.items():
            if target_lstr:
                if lstr not in target_lstr:
                    continue
            if not qaa:
                print(lstr, "query type is empty, continue")
                continue
            if size_limit:
                self.lstr_iterator[lstr] = DataLoader(qaa[:size_limit], collate_fn=QAACollator_v2(lstr),
                                                      **self.dataloader_kwargs)
            else:
                self.lstr_iterator[lstr] = DataLoader(qaa, collate_fn=QAACollator_v2(lstr),
                                                      **self.dataloader_kwargs)

    def get_fof_list(self):
        batch_buffer = []
        for _, iterator in self.lstr_iterator.items():
            for batch in iterator:
                batch_buffer.append(batch)
        shuffle(batch_buffer)
        return batch_buffer

    def get_fof_list_no_shuffle(self):
        batch_buffer = []
        for _, iterator in self.lstr_iterator.items():
            for batch in iterator:
                batch_buffer.append(batch)
        return batch_buffer

class QueryAnsweringMixDataLoader:
    def __init__(self, qaafile, target_lstr=None, size_limit = None, **dataloader_kwargs) -> None:
        self.dataloader_kwargs = dataloader_kwargs

        folder = "/".join(qaafile.split("/")[:2])
        self.lstr_iterator = OrderedDict()
        self.lstr_data = OrderedDict()
        self.lstr_qaa = {}
        samples_per_query = {}
        total_samplers = 0
        for formula in target_lstr:
            index = f"{formula2id[formula]:04d}" 
            file = f"train_type{index}_EFO1ex_qaa.json"
            with open(os.path.join(folder, file), 'rt') as f:
                lstr_qaa = json.load(f)
            self.lstr_qaa[formula] = lstr_qaa[formula]
            size_k = len(lstr_qaa[formula])
            samples_per_query[formula] = size_k
            total_samplers += size_k

        total_num_iterations = total_samplers // dataloader_kwargs['batch_size'] + 1

        self.batch_size_per_query = {
            k: samples_per_query[k] // total_num_iterations + 1
            for k in samples_per_query}
        for lstr, qaa in self.lstr_qaa.items():
            if target_lstr:
                if lstr not in target_lstr:
                    continue
            if not qaa:
                print(lstr, "query type is empty, continue")
                continue
            lstr_kwargs = copy.deepcopy(self.dataloader_kwargs)
            lstr_kwargs['batch_size'] = self.batch_size_per_query[lstr]
            if size_limit:
                self.lstr_data[lstr] = DataLoader(qaa[:size_limit], collate_fn=QAACollator_v2(lstr),
                                                  **lstr_kwargs)
                self.lstr_iterator[lstr] = iter(DataLoader(qaa[:size_limit], collate_fn=QAACollator_v2(lstr),
                                                           **lstr_kwargs))
            else:
                self.lstr_data[lstr] = DataLoader(qaa, collate_fn=QAACollator_v2(lstr), **lstr_kwargs)
                self.lstr_iterator[lstr] = iter(DataLoader(qaa, collate_fn=QAACollator_v2(lstr), **lstr_kwargs))

    def get_single_fof_list_no_shuffle(self):
        batch_buffer = {}
        for lstr in self.lstr_iterator:
            iterator = self.lstr_iterator[lstr]
            batch = next(iter(iterator))
            batch_buffer[lstr] = batch
        return batch_buffer

    def get_single_fof_list(self):
        batch_buffer = {}
        for lstr in self.lstr_iterator:
            iterator = self.lstr_iterator[lstr]
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(self.lstr_data[lstr])
                self.lstr_iterator[lstr] = iterator
                batch = next(iterator)
            batch_buffer[lstr] = batch
        return batch_buffer

    def __len__(self):
        return sum([len(iterator) for iterator in self.lstr_data.values()])


