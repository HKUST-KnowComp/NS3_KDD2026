import random
from typing import List
from collections import defaultdict, OrderedDict
from functools import cmp_to_key

from copy import deepcopy
import networkx as nx
import torch

from knovex.language.efo_lang import Conjunction
from knovex.structure.kg.graph import KnowledgeGraph
from knovex.structure.qg_embedding import AppFOQEstimator, ExtendedAppFOQEstimator

class QueryGraph(nx.MultiGraph):
    def __init__(self, input_formula: Conjunction, device):
        super().__init__()
        index2name, index2edge = OrderedDict(), OrderedDict()
        e_num, f_num = len(input_formula.existential_variable_dict), len(input_formula.free_variable_dict)
        c_num = len(input_formula.term_dict) - e_num - f_num
        for i in range(c_num):
            index2name[i] = 's' + str(i + 1)
        for j in range(e_num):
            index2name[c_num + j] = 'e' + str(j + 1 + c_num)
        for k in range(f_num):
            index2name[c_num + e_num + k] = 'f' + str(k + 1 + c_num + e_num)
        self.add_nodes_from(input_formula.term_dict.keys())
        for atomic_name in input_formula.atomic_dict:
            atomic = input_formula.atomic_dict[atomic_name]
            if atomic.negated is False:
                self.add_edge(atomic.head.name, atomic.tail.name, name=atomic.relation_name, type='positive')
            else:
                self.add_edge(atomic.head.atomic, atomic.tail.name, name=atomic.relation_name, type='negative')
        self.c_num, self.e_num, self.f_num = c_num, e_num, f_num
        self.name2node = {index2name[i]: i for i in index2name}
        self.node_dict = input_formula.term_dict
        self.edge_dict = input_formula.atomic_dict
        self.node_grounded_entity_id_dict = input_formula.term_grounded_entity_id_dict
        self.edge_grounded_entity_id_dict = input_formula.relation_grounded_id_dict
        self.lstr = input_formula.lstr
        ordering_list = self.get_ordering()
        self.ordering = {name: i for i, name in enumerate(ordering_list)}
        self.ordering_list = ordering_list
        self.device = device

    def get_ordering(self):
        """
        Get the ordering for computing the node embedding.
        """
        ordering = []
        constant_node_list = ['s' + str(i + 1) for i in range(self.c_num)]
        for i in range(self.c_num):
            ordering.append('s' + str(i + 1))
        deepcopy_g = deepcopy(self)
        deepcopy_g.remove_nodes_from(constant_node_list)
        initialized_existential, initialized_free = set(), set()
        for node in constant_node_list:
            adj_node_list = list(self.adj[node])
            for adj_node in adj_node_list:
                if 'e' in adj_node:
                    initialized_existential.add(adj_node)
                else:
                    initialized_free.add(adj_node)
        whole_distance_dict = defaultdict(int)
        for free_variable_index in range(self.f_num):
            f_name = f'f{free_variable_index + 1}'
            # f_name = f'f'
            distance_dict = nx.single_source_shortest_path_length(deepcopy_g, f_name)
            for e_node in distance_dict:
                whole_distance_dict[e_node] += distance_dict[e_node]

        def nx_ordering(g: nx.Graph, to_chose_existential, to_choose_free, existential_distance_dict):
            """
            A bit like bfs, but always postpone the free variable.
            """
            if len(g.nodes) == 1:
                return list(g.nodes)
            for node in g.nodes:
                if len(g.adj[node]) == 1:
                    if 'e' in node:
                        copy_g = deepcopy(g)
                        copy_g.remove_node(node)
                        if node in to_chose_existential:
                            next_node = list(g.adj[node])[0]
                            if 'e' in next_node:
                                to_chose_existential.add(next_node)
                            else:
                                to_choose_free.add(next_node)
                            to_chose_existential.remove(node)
                        left_ordering = nx_ordering(copy_g, to_chose_existential, to_choose_free,
                                                    existential_distance_dict)
                        final_ordering = [node] + left_ordering
                        return final_ordering
            #  We have to choose from the explored nodes here.
            if len(to_chose_existential) > 0:
                choose_node_list = list(to_chose_existential)

                def compare_node(x, y):
                    if existential_distance_dict[x] != existential_distance_dict[y]:
                        return existential_distance_dict[y] - existential_distance_dict[x]  # Choose the farthest one.
                    else:
                        return x < y  # Final method, use string name to compare.
                choose_node_list.sort(key=cmp_to_key(compare_node))
            else:  # Because we know the whole graph is connected, to choose free has nodes.
                choose_node_list = list(to_choose_free)
                choose_node_list.sort()
            to_choose_node = choose_node_list[0]
            copy_g = deepcopy(g)
            copy_g.remove_node(to_choose_node)
            to_chose_existential.discard(to_choose_node)
            to_choose_free.discard(to_choose_node)
            for next_choose_node in g.adj[to_choose_node]:
                if 'e' in next_choose_node:
                    to_chose_existential.add(next_choose_node)
                else:
                    to_choose_free.add(next_choose_node)
            left_ordering = nx_ordering(copy_g, to_chose_existential, to_choose_free, existential_distance_dict)
            final_ordering = [to_choose_node] + left_ordering
            return final_ordering

        ordering = nx_ordering(deepcopy_g, initialized_existential, initialized_free, whole_distance_dict)
        constant_ordering = [f's{i +1}' for i in range(self.c_num)]
        return constant_ordering + ordering

    def get_node_embedding(self, model: AppFOQEstimator, node_name: str, stored_embedding_dict: dict):
        if 's' in node_name:
            ent_emb = model.get_entity_embedding(
                torch.tensor(self.node_grounded_entity_id_dict[node_name]).to(self.device))
            return ent_emb
        adj_edge_list = self.edges(node_name, data=True)
        previous_edge_list = []
        for adj_edge in adj_edge_list:
            adj_node = adj_edge[1]
            if self.ordering[adj_node] < self.ordering[node_name]:
                previous_edge_list.append(adj_edge)
        previous_embedding_list = []
        for adj_edge in previous_edge_list:
            adj_node = adj_edge[1]
            attr_dict = adj_edge[2]
            pred_name = attr_dict['name']
            adj_emb = stored_embedding_dict[adj_node]
            if adj_emb is not None:
                proj_emb = model.get_projection_embedding(
                    torch.tensor(self.edge_grounded_entity_id_dict[pred_name]).to(self.device), adj_emb)
                if attr_dict['type'] == 'positive':
                    previous_embedding_list.append(proj_emb)
                else:
                    previous_embedding_list.append(model.get_negation_embedding(proj_emb))
        if len(previous_embedding_list) == 0:
            return None
        elif len(previous_embedding_list) == 1:
            final_emb = previous_embedding_list[0]
        else:
            final_emb = model.get_conjunction_embedding(previous_embedding_list)
        return final_emb

    def get_node_embedding_extended(self, model: ExtendedAppFOQEstimator, node_name: str, stored_embedding_dict: dict):
        if 's' in node_name:
            ent_emb = model.get_entity_embedding(
                torch.tensor(self.node_grounded_entity_id_dict[node_name]).to(self.device))
            return ent_emb
        adj_edge_list = self.edges(node_name, data=True)
        previous_edge_dict = defaultdict(list)
        for adj_edge in adj_edge_list:
            adj_node = adj_edge[1]
            if self.ordering[adj_node] < self.ordering[node_name]:
                previous_edge_dict[adj_node].append(adj_edge)
        if len(previous_edge_dict) == 0:
            batch_size = len(self.node_grounded_entity_id_dict['s1'])  # TODO: when create the formula, it is one batch
            return model.get_whole_embedding(batch_size)
        previous_embedding_list = []
        for adj_node in previous_edge_dict:
            adj_emb = stored_embedding_dict[adj_node]
            rel_emb_list = []
            for adj_edge in previous_edge_dict[adj_node]:
                attr_dict = adj_edge[2]
                pred_name = attr_dict['name']
                rel_emb = model.get_rel_embedding(
                    torch.tensor(self.edge_grounded_entity_id_dict[pred_name]).to(self.device))
                if attr_dict['type'] == 'positive':
                    rel_emb_list.append(rel_emb)
                else:
                    rel_emb_list.append(model.relation_negation(rel_emb))
            if len(rel_emb_list) == 1:
                final_rel_emb = rel_emb_list[0]
            else:
                final_rel_emb = model.relation_conjunction(rel_emb_list)
            proj_emb = model.get_projection_embedding_extended(final_rel_emb, adj_emb)
            previous_embedding_list.append(proj_emb)
        if len(previous_embedding_list) == 1:
            final_emb = previous_embedding_list[0]
        else:
            final_emb = model.get_conjunction_embedding(previous_embedding_list)
        return final_emb

    def get_whole_graph_embedding(self, model: AppFOQEstimator):
        embedding_dict = {}
        for node in self.ordering_list:
            node_emb = self.get_node_embedding(model, node, embedding_dict)
            embedding_dict[node] = node_emb
        if self.f_num == 1:
            return [embedding_dict['f']]
        elif self.f_num == 2:
            return [embedding_dict['f1'], embedding_dict['f2']]
        else:
            return [embedding_dict['f1'], embedding_dict['f2'] , embedding_dict['f3']]

    def get_whole_graph_embedding_extended(self, model: ExtendedAppFOQEstimator):
        embedding_dict = {}
        for node in self.ordering_list:
            node_emb = self.get_node_embedding_extended(model, node, embedding_dict)
            embedding_dict[node] = node_emb
        return [embedding_dict['f1']]

class ConjQueryGraph(nx.MultiGraph):
    def __init__(self, batch_query):
        super().__init__()
        self.batch_size = len(batch_query[1])
        data_list = batch_query[0][0].to_data_list()
        self.lstr = data_list[0].lstr
        self.node_index = data_list[0].x[:, 1]
        self.node_attr = torch.stack([data.x[:, 0] for data in data_list], dim=0)
        self.edge_index = data_list[0].edge_index
        self.edge_attr = torch.stack([data.edge_attr for data in data_list], dim=0)
        self.nodes = batch_query[0][0].x # [batch * nodes, attr]
        self.preserved_edges = torch.ones(self.edge_index.shape[1]) == 1 
        self.name2node, self.node2name = {}, {}
        self.node2count = {'s':[], 'e':[], 'f':[]}
        self.leaf_nodes = {}
        for id_node, node_tensor in enumerate(self.nodes[:len(self.nodes) // self.batch_size]):
            if node_tensor[1] == 0:
                node_key = 's'
            elif node_tensor[1] == 1:
                node_key = 'e'
            elif node_tensor[1] == 2:
                node_key = 'f'
            else:
                print('wrong')
            self.node2name[id_node] = f'{node_key}{len(self.node2count[node_key])+1}'
            self.name2node[f'{node_key}{len(self.node2count[node_key])+1}'] = id_node
            self.node2count[node_key].append(id_node)
        
        self.cache = {}
        self.var_domain = {}
        self.var_assign = {}
    
        # self.node_dict = query_graph.node_dict

        # self.edge_dict = query_graph.edge_dict
        # self.lstr = input_formula.lstr
        # self.var_domain = {}
        # self.n_edges_f = defaultdict(list)

        # self.nodes_f = [node for node in self.node_dict if 'f' in node]
        # self.nodes_e = [node for node in self.node_dict if 'e' in node]

        # for n_edge in self.n_edges:
        #     atomic = self.edge2atomic[n_edge]
        #     if atomic.negated is False:
        #         self.add_edge(atomic.head.name, atomic.tail.name, name=n_edge, type='positive')
        #     else:
        #         self.add_edge(atomic.head.name, atomic.tail.name, name=n_edge, type='negative')
        #     for free_node in self.nodes_f:
        #         if free_node in n_edge:
        #             self.n_edges_f[free_node].append(n_edge)

        # self.subqg_f = SubQG_FreeVars(self)
        # self.ordering_e = self.get_ordering_e_short_path()
    
    def get_ordering_e_short_path(self, free_node, is_path = False):
        shortest_path_dict = {}
        for node in self.node_dict:
            if "e" in node:
                shortest_path_dict[node] = nx.shortest_path(self, node, free_node)
        self.ordering_e = sorted(shortest_path_dict, key=lambda x: len(shortest_path_dict[x]),  reverse=False)
        if is_path:
            return shortest_path_dict[node] , self.ordering_e
        else:
            return self.ordering_e

    def dummy_f_sets(self, dummy_f_sets):
        # make the free variables in target_f_sets dummy existenial variable.
        dummy_f2target = {}
        for i, idx_dummy_f in enumerate(dummy_f_sets):
            dummy_node_f = f'f{idx_dummy_f+1}'
            target = f'e{len(self.nodes_e)+1+i}'  
            dummy_f2target[dummy_node_f] = target
            self.node_dict[dummy_node_f].name = target
            self.node_dict[dummy_node_f].state = 1
            self.node_dict[target] =  self.node_dict[dummy_node_f]  
            del self.node_dict[dummy_node_f]

            for n_edge, atomic in self.edge2atomic.items():
                if atomic.head.name == dummy_node_f:
                    atomic.head = self.node_dict[target]
                elif atomic.tail.name == dummy_node_f:
                    atomic.tail = self.node_dict[target]

            for n_edge in self.n_edges:
                if dummy_node_f in n_edge:
                    new_edge = n_edge.replace(dummy_node_f, target)
                    self.edge2atomic[new_edge] =  self.edge2atomic[n_edge]
                    del self.edge2atomic[n_edge]

            self.n_edges = list(self.edge2atomic.keys())
            self.lstr = self.lstr.replace(dummy_node_f, target)

            edges_to_add, edges_to_remove = [], []
            for edge in self.edges(dummy_node_f, data=True, keys=True):
                # 收集所有与 dummy_node_f 相连的边
                edges_to_remove.append((edge[0], edge[1], edge[2]))  # 准备要删除的旧边
                edge[3]['name'] = edge[3]['name'].replace(dummy_node_f, target)
                if edge[0] == dummy_node_f:
                    edges_to_add.append((target, edge[1],  edge[2], edge[3]))
                else:  # 准备要添加的新边
                    edges_to_add.append(( edge[0], target,  edge[2], edge[3]))

            # 执行添加和删除操作
            self.remove_edges_from(edges_to_remove)
            self.add_edges_from(edges_to_add)


        return dummy_f2target


    def transform_f2e(self, preserve_f_nodes):
        # 获取存在的节点
        preserved_start_nodes = self.edge_index[0, self.preserved_edges].tolist()
        preserved_end_nodes = self.edge_index[1, self.preserved_edges].tolist()

        existed_nodes = set(preserved_start_nodes).union(preserved_end_nodes)        
        todo_id_nodes = {id_node for id_node in existed_nodes if id_node not in preserve_f_nodes and 'f' in self.node2name[id_node]}
        f2e = {}
        for todo_id_node in todo_id_nodes:
            todo_name_node = self.node2name[todo_id_node]
            self.node_index[todo_id_node] = 1
            new_node_name = f'e{(self.node_index == 1).sum().item()}'
            self.lstr = self.lstr.replace(todo_name_node, new_node_name)
            f2e[todo_name_node] = new_node_name
            self.node2name[todo_id_node] = new_node_name
        # self.ordering_e = self.get_ordering_e_short_path(target_node_f)

        return f2e
    
    def find_leaf_node(self):
        """
        Find a leaf node with least possible candidate. The now-asking variable is first.
        """
        self.leaf_nodes, leaf_f_nodes = {}, {} # Makr sure existential leaf node is first
        node2adjacency = defaultdict(set)
        for i in range(self.edge_index.shape[1]):
            if self.preserved_edges[i]:
                node2adjacency[self.edge_index[0][i].item()].add(self.edge_index[1][i].item())
        for node in node2adjacency:
            if len(node2adjacency[node]) == 1 and node != node2adjacency[node]:
                if self.node_index[node].item() == 1:
                    self.leaf_nodes[node] = node2adjacency[node]
                elif self.node_index[node].item() == 2:
                        leaf_f_nodes[node] = node2adjacency[node]
        self.leaf_nodes.update(leaf_f_nodes)
        return len(self.leaf_nodes) > 0
    
    def get_ordering4f(self, free_node):
        node2adjacency = defaultdict(set)
        for i in range(self.edge_index.shape[1]):
            if self.preserved_edges[i]:
                node2adjacency[self.edge_index[0][i].item()].add(self.edge_index[1][i].item())
        ordering_e, unobserved_e = [], self.get_cur_nodes(node_type=1).difference({free_node})
        cur_node = free_node
        while len(unobserved_e) > 0:
            next_node = list(node2adjacency[cur_node].intersection(unobserved_e))[0]
            unobserved_e.remove(next_node)
            ordering_e.append(next_node)
            cur_node = next_node

        return ordering_e

    def get_cur_nodes(self, node_type=-1):
        heads, tails = self.edge_index[:, self.preserved_edges].tolist()
        cur_nodes = set(heads).intersection(set(tails))
        if node_type >= 0:
            return {node for node in cur_nodes if self.node_index[node].item() == node_type}
        else:
            return cur_nodes


    def add_merged_node(self, name_merged_node, joint_indices):
        # We add a new F node to represent the joint node and 
        # change the nodes involved in selected_fs as this new node in each edge.
        if 'old_edge_index' not in self.cache:
            self.cache['old_edge_index'] = self.edge_index.clone()
        if 'node2name' not in self.cache:
            self.cache['node2name'] = deepcopy(self.node2name)

        name_merged_fs = set(name_merged_node.split('_'))
        self.node_index = torch.cat([self.node_index, torch.tensor([2])]) 
        self.node2name[len(self.node_index) - 1] = name_merged_node
        self.name2node[name_merged_node] = len(self.node_index) - 1

        for id_edge in range(self.edge_index.shape[1]):
            head, tail = self.edge_index[:, id_edge].tolist()
            if set(self.node2name[head].split('_')).issubset(name_merged_fs): # if the head is merged, repleace it
                self.edge_index[0, id_edge] = len(self.node_index) - 1
            if set(self.node2name[tail].split('_')).issubset(name_merged_fs):
                self.edge_index[1][id_edge] = len(self.node_index) - 1

        self.var_assign[len(self.node_index) - 1] = joint_indices.unsqueeze(0)
    
    def find_sub_id(self, id_ht, id_edge):
        if 'old_edge_index' not in self.cache: # Don't have merged node
            return -1, self.edge_index[id_ht, id_edge].item()
        old_id_node = self.cache['old_edge_index'][id_ht, id_edge].item()
        name_merged_node = self.node2name[len(self.name2node)-1]
        for sub_id, name_f in enumerate(name_merged_node.split('_')):
            if name_f == self.node2name[old_id_node]:
                return sub_id, old_id_node
        return -1, self.edge_index[id_ht, id_edge].item()
