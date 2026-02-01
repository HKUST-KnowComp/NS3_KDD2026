"""
This file defines the EFO language and connect it to graph ML representation DNF.
In the future, it can be also used in CNF.

When consider the EFO language, we need to consider the following assumptions:
1. The language is first-order logic.
2. The formula is already in prenex normal form.

There are three parts of the code
1. Language
2. Partial Interpretation
3. PyG graph

## Part 1. Language
The language is, in general, disentangled from the structure.
In this part, we handle the string presentation and python object
presentation of the language.
- Python objects and classes:
    - Lobject
        - Term (can be partially interpreted)
        - Formula
            - Atomic (the relation / atomicicate can be partially interpreted)
            - Connective
                - Negation
                - Conjunction
                - Disjunction
- String presentation, to and from:
    - Formula.lstr(): get lstr
    - parse_lstr_to_lformula(): parse lstr

## Part 1.2 Partial Interpretation

The partial interpretation is the interpretation of the constants and relations.
In the partial interpretation, we only interpret the constants and relations.
This is managed in a dict of stuff.

This is implemented in all Lobject classes.
- Lobject.set_interpretation()

## Part 2. Query

The query is the main object that connects the language to the graph.
There are two classes that we need to implement
1. EFO query
2. Conjunctive query

The first one is the main object that we need to implement.
The second one put does not allow the disjunction. Therefore, conjunctive query
is a special case and can be converted into PyG graphs.

## Part 3. Graph

"""

from abc import abstractmethod
from collections import defaultdict
from typing import Dict, List, NewType, Tuple
from copy import deepcopy


import torch
import numpy as np
import random
from constraint import *
from torch_geometric.data import Data
from knovex.structure.kg.graph import KnowledgeGraph, labeling_triples, kg2matrix

from knovex.structure.kg.index import KGIndex

LStr = NewType("LStr", str)


############################################
# Language
############################################


class Lobject:
    """
    Lobject is the abstract class for all Language objects.

    Here is the inheritance structure of the language objects:
    Lobject
        - Term
        - Formula
            - Atomic
            - Connective
                - Negation
                - Conjunction
                - Disjunction
                - ...
    """

    op = "ABSTRACTLOBJECT"
    kvcache = {}  # a general kv-cache for storage of all levels.

    @abstractmethod
    def lstr(self) -> LStr:
        pass

    @abstractmethod
    def parse(self, lstr: LStr) -> "Lobject":
        pass

    @abstractmethod
    def append_interpretation(self, interp_dict: Dict[str, int]):
        pass

    def __repr__(self):
        return self.lstr()


class Term(Lobject):
    CONSTANT = 0
    EXISTENTIAL = 1
    FREE = 2

    op = "term"

    def __init__(self, label, name):
        self.name, self.label = name, label
        self.parent_atomicicate = None

        # the map that maps the term into specific entity.
        # it is a list of entity ids.
        self.interp_list = []

    def lstr(self) -> str:
        return self.name

    def append_interpretation(self, interp_dict: Dict[str, int]):
        if self.label == Term.CONSTANT:
            val = interp_dict[self.name]
            if val is not None:
                self.interp_list.append(val)
                interp_dict[self.name] = None
                # once we append the interpretation, we remove the key from the
                # dictionary. the name is the unique key for the term.
                # also, we allow one term name to be used multiple times in the
                # same query.


class Formula(Lobject):
    def __init__(self) -> None:
        super().__init__()

    @abstractmethod
    def get_atomics(self) -> Dict[str, "Atomic"]:
        pass


class Atomic(Formula):
    op = "atomic"

    def __init__(self, relation_name: str, head: Term, tail: Term) -> None:
        self.relation_name = relation_name
        self.head = head
        self.tail = tail

        self.negated = False

        self.head.parent_atomicicate = self
        self.tail.parent_atomicicate = self

        self.interp_list = []

    def lstr(self):
        lstr = f"{self.relation_name}({self.head.name},{self.tail.name})"
        return lstr

    def get_atomics(self) -> Dict[str, "Atomic"]:
        ans = {self.lstr(): self}
        return ans

    def append_interpretation(self, interp_dict: Dict[str, int]):
        val = interp_dict[self.relation_name]

        self.head.append_interpretation(interp_dict)
        self.tail.append_interpretation(interp_dict)

        if val is not None:
            self.interp_list.append(val)
            interp_dict[self.relation_name] = None


class Connective(Formula): ...


class Negation(Connective):
    op = "neg"

    def __init__(self, formula: Formula) -> None:
        self.formula = formula

    def lstr(self) -> str:
        lstr = f"!({self.formula.lstr()})"
        return lstr

    def get_atomics(self) -> Dict[str, "Atomic"]:
        ans = {}
        ans.update(self.formula.get_atomics())
        return ans

    def append_interpretation(self, interp_dict):
        self.formula.append_interpretation(interp_dict)


class Conjunction(Connective):
    op = "conj"

    def __init__(self, formulas: List[Formula]) -> None:
        self.formulas = formulas

    def lstr(self):
        lstr = "&".join(f"({f.lstr()})" for f in self.formulas)
        return lstr

    def get_atomics(self) -> Dict[str, "Atomic"]:
        ans = {}
        for f in self.formulas:
            ans.update(f.get_atomics())
        return ans

    def append_interpretation(self, interp_dict):
        to_update_dict = deepcopy(interp_dict)
        for f in self.formulas:
            f.append_interpretation(to_update_dict)


class Disjunction(Connective):
    op = "disj"

    def __init__(self, formulas: List[Formula]) -> None:
        self.formulas = formulas

    def lstr(self):
        lstr = "|".join(f"({f.lstr()})" for f in self.formulas)
        return lstr

    def get_atomics(self) -> Dict[str, "Atomic"]:
        ans = {}
        for f in self.formulas:
            ans.update(f.get_atomics())
        return ans

    def append_interpretation(self, interp_dict):
        for f in self.formulas:
            f.append_interpretation(interp_dict)


def remove_outmost_backets(lstr: str):
    if not (lstr[0] == "(" and lstr[-1] == ")"):
        return lstr

    bracket_stack = []
    for i, c in enumerate(lstr):
        if c == "(":
            bracket_stack.append(i)
        elif c == ")":
            left_bracket_index = bracket_stack.pop(-1)

    assert len(bracket_stack) == 0
    if left_bracket_index == 0:
        return lstr[1:-1]
    else:
        return lstr


def remove_brackets(lstr: str):
    new_lstr = remove_outmost_backets(lstr)
    while new_lstr != lstr:
        lstr = new_lstr
        new_lstr = remove_outmost_backets(lstr)
    return lstr


def map_term_name_to_type(name: str):
    c = name[0]

    lookup_dict = {
        "e": Term.EXISTENTIAL,
        "f": Term.FREE,
        "s": Term.CONSTANT,
    }

    if c in lookup_dict:
        return lookup_dict[c]
    else:
        raise ValueError(f"Unknown term type {c}")


def identify_top_binary_operator(lstr: str):
    """
    identify the top-level binary operator
    """
    _lstr = remove_brackets(lstr)
    bracket_stack = []
    for i, c in enumerate(_lstr):
        if c == "(":
            bracket_stack.append(i)
        elif c == ")":
            bracket_stack.pop(-1)
        elif c in "&|" and len(bracket_stack) == 0:
            return c, i
    return None, -1


def parse_lstr_to_lformula(lstr: str) -> Formula:
    term_registry = {}
    atomic_registry = {}

    def _parse_term(term_name):
        if term_name not in term_registry:
            term = Term(label=map_term_name_to_type(term_name), name=term_name)
            term_registry[term_name] = term
        return term_registry[term_name]

    def _parse_atomic(relation_name, term1_name, term2_name):
        term1 = _parse_term(term1_name)
        term2 = _parse_term(term2_name)
        _atomic = Atomic(relation_name=relation_name, head=term1, tail=term2)
        alstr = _atomic.lstr()
        if alstr not in atomic_registry:
            atomic_registry[_atomic.lstr()] = _atomic
        return atomic_registry[_atomic.lstr()]

    def _parse_lstr_to_lformula(lstr: str) -> Formula:
        """
        Parse the string (lstr) to a logical formula object.

        Args:
            lstr (str): The logical string to parse.

        Returns:
            Formula: The parsed logical formula object.

        Raises:
            ValueError: If the input string is invalid or cannot be parsed.
        """
        if not lstr:
            raise ValueError("Input string is empty")

        _lstr = remove_brackets(lstr)

        if not _lstr:
            raise ValueError("Input string is invalid after removing brackets")

        binary_operator, binary_operator_index = identify_top_binary_operator(
            _lstr
        )

        if binary_operator_index >= 0:
            left_lstr = _lstr[:binary_operator_index]
            right_lstr = _lstr[binary_operator_index + 1 :]
            left_formula = _parse_lstr_to_lformula(left_lstr)
            right_formula = _parse_lstr_to_lformula(right_lstr)
            if binary_operator == "&":
                return Conjunction(formulas=[left_formula, right_formula])
            elif binary_operator == "|":
                return Disjunction(formulas=[left_formula, right_formula])
            else:
                raise ValueError(f"Unknown binary operator: {binary_operator}")
        # Identify top-level operator
        elif _lstr[0] == "!":
            sub_lstr = _lstr[1:]
            sub_formula = _parse_lstr_to_lformula(sub_lstr)
            if sub_formula.op == "atomic":
                return Negation(formula=sub_formula)
            else:
                raise ValueError("Invalid negation format", _lstr)
        else:  # Parse atomicicate
            if _lstr[-1] != ")":
                raise ValueError("atomicicate string must end with ')'")

        try:
            relation_name, right_lstr = _lstr.split("(")
            right_lstr = right_lstr[:-1]
            term1_name, term2_name = right_lstr.split(",")
        except ValueError:
            raise ValueError("Invalid atomicicate format {}".format(_lstr))

        atomicicate = _parse_atomic(relation_name, term1_name, term2_name)
        return atomicicate

    return _parse_lstr_to_lformula(lstr)


def push_negations(formula: Formula):
    """
    Push the negations down to the atomic formula.
    """
    fop = formula.op
    if fop == "atomic":
        return formula
    elif fop in ["conj", "disj"]:
        return type(formula)([push_negations(f) for f in formula.formulas])
    elif fop == "neg":
        sub = formula.formula
        sop = sub.op
        if sop == "atomic":
            return formula
        elif sop in ["conj", "disj"]:
            new_f = [push_negations(Negation(f)) for f in sub.formulas]
            return Disjunction(new_f) if sop == "conj" else Conjunction(new_f)
        elif sop == "neg":
            return push_negations(sub.formula)
        else:
            raise ValueError("Not supported sub-formula type {}".format(sop))
    else:
        raise ValueError("Not supported formula type {}".format(fop))


def push_conjunctions(formula: Formula):
    """
    Push conjunctions down to the atomic formulas.

    This function follows the assumption
    1. All disjunction and conjunction are binary.
    """
    if formula.op in ("atomic", "neg"):
        return formula

    if formula.op in ("conj", "disj"):
        left, right = (push_conjunctions(f) for f in formula.formulas)

        if formula.op == "conj":
            # Only distribute if either side is a disjunction
            if left.op == "disj":
                la, lb = left.formulas
                return Disjunction(
                    [
                        push_conjunctions(Conjunction([la, right])),
                        push_conjunctions(Conjunction([lb, right])),
                    ]
                )
            if right.op == "disj":
                ra, rb = right.formulas
                return Disjunction(
                    [
                        push_conjunctions(Conjunction([left, ra])),
                        push_conjunctions(Conjunction([left, rb])),
                    ]
                )
            return Conjunction([left, right])

        # formula.op == "disj"
        return Disjunction([left, right])

    raise ValueError("Not supported formula type {}".format(formula.op))


def retrieve_conjunctive_queries_from_dnf(formula: Formula):
    """
    Retrieve the conjunctive queries from the formula.
    """
    if formula.op == "disj":
        conjunctive_query_list = []
        for f in formula.formulas:
            conjunctive_query_list.extend(
                retrieve_conjunctive_queries_from_dnf(f)
            )
        return conjunctive_query_list
    elif formula.op in ["conj", "atomic", "neg"]:
        return [formula]
    else:
        raise ValueError("Not supported formula type {}".format(formula.op))


def retrieve_atomic_queries_from_conjunctive_queries(formula: Formula):
    """
    Retrieve the atomic queries from the formula.
    """
    if formula.op == "conj":
        atomic_query_list = []
        for f in formula.formulas:
            atomic_query_list.extend(
                retrieve_atomic_queries_from_conjunctive_queries(f)
            )
        return atomic_query_list
    elif formula.op in ["atomic", "neg"]:
        return [formula]
    else:
        raise ValueError("Not supported formula type {}".format(formula.op))


def transform_to_dnf(formula: Formula):
    """
    Transform the disjunction to the top level.

    The goal is that:
    1. The disjunction only appears in the top level.
    2. The negation only appears in the atomic formula.
    3. Additionally, the top-level disjunction contains all formulaes.
    """

    # step 1: push the negations
    formula = push_negations(formula)

    # step 2: push the disjunctions
    formula = push_conjunctions(formula)

    # step 3: make the disjunction and conjunction multi-ary
    if formula.op == "disj":
        conj_list = retrieve_conjunctive_queries_from_dnf(formula)
    else:
        conj_list = [formula]

    flatten_conj_list = []
    for conj in conj_list:
        flatten_conj_list.append(
            Conjunction(retrieve_atomic_queries_from_conjunctive_queries(conj))
        )

    dnf = Disjunction(flatten_conj_list)
    return dnf


class EFOQuery:
    """
    The EFO formula with only one variable.

    self.formula is parsed from the formula and provide the operator tree for
        evaluation
    self.atomic_dict stores each atomicicates by its name, which are edges
    self.term_dict stores each symbol by its name

    self.easy_answer_list list for easy answers
    self.hard_answer_list list for hard answers

    each 'answer' is a dict whose keys are the variable and values are the
    list of possible answers

    There are three functions

    1. parse the query language and organize it into its internal presentation
        - internal presentation: self.atomic_dict, self.term_dict
    2. add instantiation to the internal presentation (entities and relations)
        - append_qaa_instance
    3. convert the internal presentation to PyG graph
        - get_pyg_graph_list_by_sub_conjunctive_queries
    """

    def __init__(self, formula: Formula) -> None:
        # this is the formula and we don't change it!
        self.formula: Formula = formula
        # we don't maintain the additional version of formula
        # self.dnf_formula: Formula = transform_to_dnf(formula)

        # easy and hard answers
        self.easy_answer_list = []
        self.hard_answer_list = []

        # calculate the term and atomic dict
        self.term_dict: Dict[LStr, Term] = {}
        self.atomic_dict: Dict[LStr, Atomic] = {}
        self.term_name2atomic_name_list = defaultdict(list)
        self.term_grounded_entity_id_dict = defaultdict(list)
        self.relation_grounded_id_dict = defaultdict(list)


        for alstr, atomic in self.formula.get_atomics().items():
            self.atomic_dict[alstr] = atomic
            self.term_name2atomic_name_list[atomic.head.name].append(alstr)
            self.term_name2atomic_name_list[atomic.tail.name].append(alstr)

            if atomic.head.name not in self.term_dict:
                self.term_dict[atomic.head.name] = atomic.head
            else:
                assert id(self.term_dict[atomic.head.name]) == id(atomic.head)

            if atomic.tail.name not in self.term_dict:
                self.term_dict[atomic.tail.name] = atomic.tail
            else:
                assert id(self.term_dict[atomic.tail.name]) == id(atomic.tail)

        for term_name, term in self.term_dict.items():
            self.term_grounded_entity_id_dict[term_name] = term.interp_list

        for atomic_name, atomic in self.atomic_dict.items():
            self.relation_grounded_id_dict[atomic.relation_name] = atomic.interp_list

    @classmethod
    def from_lstr(cls, lstr: LStr) -> "EFOQuery":
        return cls(formula=parse_lstr_to_lformula(lstr))

    def append_qaa_instance(self, append_dict, easy_answers, hard_answers):
        """
        Append a query-easy_answer-hard_answer instance to the EFOQuery object
        """
        # prepare the easy and hard answers
        self.easy_answer_list.append(easy_answers)
        self.hard_answer_list.append(hard_answers)

        # append the interpretation
        # Note:
        # Because we don't create or distroy new Terms and Atomic in
        # transformation of DNF, we can update all python objects of Term and
        # Atomic directly from the self.formula. All changes also applies to
        # self.dnf_formula.

        _copy_append_dict = append_dict.copy()

        self.formula.append_interpretation(_copy_append_dict)

        assert len(self.easy_answer_list) == self.num_instances
        assert len(self.easy_answer_list) == len(self.hard_answer_list)

    def pop_interpretation(self, index, pop_dict):
        for pop_key in pop_dict:
            if pop_key in self.term_dict:
                self.term_grounded_entity_id_dict[pop_key].pop(index)
            else:
                self.relation_grounded_id_dict[pop_key].pop(index)

    def sample_query(self, data_kg: KnowledgeGraph, strict_meaningful_negation: bool, original_kg_matrix=None,
                     max_answer_size: int = None):
        """
        Same relation should not exist multiple times! Which means that multiple 'r1' is not allowed.
        Very important so that we can ground entity then atomicicate, separately.

        We return two things, 1.the grounding dict, 2. the list of answer tuple
        # FIXME: kg.nodeor changes over time, causing problems when sampling the tail entity.
        """
        grounded_dict = {}
        sub_graph_edge, sub_graph_negation_edge, pos_graph_nodes, pos_graph_edge = [], [], set(), set()
        free_variable_list = list(self.free_variable_dict.keys())
        for atomic in self.atomic_dict.values():
            atomic_triples = (atomic.head.name, atomic.relation_name, atomic.tail.name)
            if atomic.negated:
                sub_graph_negation_edge.append(atomic_triples)
            else:
                sub_graph_edge.append(atomic_triples)
                pos_graph_nodes.add(atomic.head.name)
                pos_graph_nodes.add(atomic.tail.name)
                pos_graph_edge.add((atomic.head.name, atomic.tail.name))
        sub_kg_index = KGIndex()
        sub_kg_index.map_entity_name_to_id = {term: 0 for term in self.term_dict}
        sub_kg_index.map_relation_name_to_id = {atomic.relation_name: 0 for atomic in self.atomic_dict.values()}
        connected_sub_graph_edge = deepcopy(sub_graph_edge)  # Connect kg ensures meaningful negation.
        for negative_triples in sub_graph_negation_edge:
            neg_head, neg_rel, neg_tail = negative_triples  # Find edge that is not seen but both nodes have.
            if neg_head in pos_graph_nodes and neg_tail in pos_graph_nodes and \
                    (neg_head, neg_tail) not in pos_graph_edge and (neg_tail, neg_head) not in pos_graph_edge:
                connected_sub_graph_edge.append(negative_triples)
        labeled_connected_triples, node2index, index2node = labeling_triples(connected_sub_graph_edge)
        labeled_sub_graph_edge, _, _ = labeling_triples(sub_graph_edge)
        connected_kg = KnowledgeGraph(labeled_connected_triples, sub_kg_index)
        sub_kg = KnowledgeGraph(labeled_sub_graph_edge, sub_kg_index)
        connect_kg_matrix = kg2matrix(connected_kg, use_connected_part=True)
        if original_kg_matrix is None:
            original_kg_matrix = kg2matrix(data_kg)
        node_be_anchor = [True if 's' in index2node[index] else False for index in index2node]
        proper_answer_got = False
        while not proper_answer_got:
            grounded_entity_list, exist_grounding = ground_variable(connect_kg_matrix, original_kg_matrix)
            while not exist_grounding:
                grounded_entity_list, exist_grounding = ground_variable(connect_kg_matrix, original_kg_matrix)
            grounded_relation_dict = ground_relation(grounded_entity_list, sub_kg, data_kg)
            grounded_entity_dict = {index2node[index]: int(grounded_entity_list[index])
                                    for index in range(len(grounded_entity_list)) if node_be_anchor[index]}
            grounded_dict.update(grounded_relation_dict)
            grounded_dict.update(grounded_entity_dict)
            self.formula.append_interpretation(grounded_dict)
            now_index = max([len(grounded) for grounded in self.term_grounded_entity_id_dict.values()]) - 1
            negation_atomic_list = [negation_edge[1] for negation_edge in sub_graph_negation_edge]
            full_answer = self.deterministic_query_set(now_index, data_kg, negation_atomic_list, True)
            if full_answer and (max_answer_size is None
                                or max([len(full_answer[free]) for free in free_variable_list]) <= max_answer_size):
                proper_answer_got = True
            else:
                self.pop_interpretation(now_index, grounded_dict)
                continue
            if len(free_variable_list) == 1:
                free_variable = free_variable_list[0]
                epfo_answer_tuple = set()
                for ans in full_answer[free_variable]:
                    epfo_answer_tuple.add((ans,))
            else:
                epfo_answer_tuple = self.deterministic_query_set_with_initialization(
                    now_index, data_kg, negation_atomic_list, False, full_answer)
            self.pop_interpretation(now_index, grounded_dict)
        final_answer_tuple = deepcopy(epfo_answer_tuple)
        answer_has_changed = False
        if sub_graph_negation_edge:  # Actually, we only consider the case of only one negation edge.
            neg_edges = [[head, rel, tail, int(head not in node2index) + int(tail not in node2index)]
                         for head, rel, tail in sub_graph_negation_edge]
            grounded_neg_atomic = {rel: False for head, rel, tail in sub_graph_negation_edge}
            # The answer list of free variables, however, not true answer, but the candidate list of each variable.
            # sorted(neg_edges, key=lambda x: x[3])
            now_head, now_atomicicate, now_tail, not_in_node_num = neg_edges.pop(0)
            if not_in_node_num == 0:  # Both head and tail has already been grounded, find an edge for restriction.
                head_entity, tail_entity = grounded_entity_list[node2index[now_head]], \
                    grounded_entity_list[node2index[now_tail]]
                neg_try_rel_set = data_kg.ht2r[(head_entity, tail_entity)]
                head_candidate, tail_candidate = full_answer[now_head], full_answer[now_tail]
                head_constraint = set.union(*[set(data_kg.node2or[head].keys()) for head in head_candidate])
                tail_constraint = set.union(*[set(data_kg.node2ir[tail].keys()) for tail in tail_candidate])
                neg_candidate_set = head_constraint.intersection(tail_constraint)
                other_to_try = neg_candidate_set.difference(neg_try_rel_set)
                neg_candidate_list = list(neg_try_rel_set) + list(other_to_try)
                not_meaningful_candidate = []
                for i in range(min(len(neg_candidate_list), len(neg_try_rel_set) + 10)):
                    guess_atomicicate = neg_candidate_list[i]
                    grounded_dict[now_atomicicate] = guess_atomicicate
                    self.append_relation_and_symbols(grounded_dict)
                    final_answer_tuple = self.deterministic_query_set_with_initialization(
                        now_index, data_kg, [neg_edge[1] for neg_edge in neg_edges], False, full_answer)
                    self.pop_interpretation(now_index, grounded_dict)
                    if final_answer_tuple and final_answer_tuple != epfo_answer_tuple:
                        grounded_neg_atomic[now_atomicicate] = True
                        break
                    elif final_answer_tuple:
                        not_meaningful_candidate.append(guess_atomicicate)
                else:
                    if not_meaningful_candidate:
                        guess_atomicicate = random.choice(not_meaningful_candidate)
                        final_answer_tuple = epfo_answer_tuple
                    else:
                        guess_atomicicate = random.sample(set(range(0, data_kg.num_relations)) - neg_candidate_set, 1)[0]
                        #  answer_has_changed = True
                        #  when guess atomicicate is not in the candidate set, it does not change final ans
                    grounded_dict[now_atomicicate] = guess_atomicicate
            elif not_in_node_num == 1:  # Need to ground an edge along with new node.
                answer_has_changed = True
                if now_head in node2index:  # Tail is ungrounded anchor node
                    head_candidate = full_answer[now_head]
                    for now_try_time in range(10):
                        if len(head_candidate) > 1:
                            to_delete_head = random.sample(head_candidate, 1)[0]
                            guess_atomicicate = random.sample(data_kg.node2or[to_delete_head].keys(), 1)[0]
                            guess_tail = random.sample(data_kg.hr2t[(to_delete_head, guess_atomicicate)], 1)[0]
                        else:
                            guess_tail = random.sample(data_kg.node2ir.keys(), 1)[0]
                            guess_atomicicate = random.sample(data_kg.node2ir[guess_tail].keys(), 1)[0]
                        if len(head_candidate - data_kg.tr2h[(guess_tail, guess_atomicicate)]) > 0:
                            grounded_dict[now_tail] = guess_tail
                            grounded_dict[now_atomicicate] = guess_atomicicate
                            grounded_neg_atomic[now_atomicicate] = True
                            node2index[now_tail] = len(node2index)
                            break
                    else:
                        guess_tail = random.sample(data_kg.node2ir.keys(), 1)[0]
                        guess_atomicicate = random.sample(data_kg.node2ir[guess_tail].keys(), 1)[0]
                        grounded_dict[now_tail] = guess_tail
                        grounded_dict[now_atomicicate] = guess_atomicicate
                        node2index[now_tail] = len(node2index)
                else:
                    tail_candidate = full_answer[now_tail]
                    for now_try_time in range(10):
                        if len(tail_candidate) > 1:
                            to_delete_tail = random.sample(tail_candidate, 1)[0]
                            guess_atomicicate = random.sample(data_kg.node2ir[to_delete_tail].keys(), 1)[0]
                            guess_head = random.sample(data_kg.tr2h[(to_delete_tail, guess_atomicicate)], 1)[0]
                        else:
                            guess_head = random.sample(data_kg.node2or.keys(), 1)[0]
                            guess_atomicicate = random.sample(data_kg.node2or[guess_head].keys(), 1)[0]
                        if len(tail_candidate - data_kg.hr2t[(guess_head, guess_atomicicate)]) > 0:
                            grounded_dict[now_head] = guess_head
                            grounded_dict[now_atomicicate] = guess_atomicicate
                            grounded_neg_atomic[now_atomicicate] = True
                            node2index[now_tail] = len(node2index)
                            break
                    else:
                        guess_head = random.sample(data_kg.node2or.keys(), 1)[0]
                        guess_atomicicate = random.sample(data_kg.node2or[guess_head].keys(), 1)[0]
                        grounded_dict[now_head] = guess_head
                        grounded_dict[now_atomicicate] = guess_atomicicate
                        node2index[now_tail] = len(node2index)
            else:
                assert False, "There should not be an existential node that only connected to negation edge"
        if strict_meaningful_negation and sub_graph_negation_edge and False in grounded_neg_atomic.values():
            return None, None, None
        if answer_has_changed:
            return grounded_dict, None, full_answer
        else:
            return grounded_dict, final_answer_tuple, full_answer

    def construct_now_candidate_set(self, index, kg_graph: KnowledgeGraph):
        now_term_candidate = defaultdict(set)
        free_variable_list = []
        for term_name in self.term_dict:
            if term_name in self.term_grounded_entity_id_dict and \
                    len(self.term_grounded_entity_id_dict[term_name]) > index:
                now_term_candidate[term_name] = {self.term_grounded_entity_id_dict[term_name][index]}
            else:
                now_term_candidate[term_name] = set(range(kg_graph.num_entities))
            if 'f' in term_name:
                free_variable_list.append(term_name)
        free_variable_list.sort()
        return now_term_candidate, free_variable_list

    def construct_query_graph(self, index, skip_relation: List = None) -> \
            [KnowledgeGraph, KnowledgeGraph]:
        """
        Construct the query graph, for simplicity, it is split into two graphs, positive one and negative one.
        """
        sub_graph_edge, sub_graph_negation_edge = [], []
        skip_relation = [] if not skip_relation else skip_relation
        for atomic_name, atomic in self.atomic_dict.items():
            if atomic.relation_name not in skip_relation:
                relation_triples = (atomic.head.name, self.relation_grounded_id_dict[atomic.relation_name][index], atomic.tail.name)
                if atomic.negated:
                    sub_graph_negation_edge.append(relation_triples)
                else:
                    sub_graph_edge.append(relation_triples)
        sub_kg_index = KGIndex()
        sub_kg_index.map_entity_name_to_id = {term: 0 for term in self.term_dict}
        sub_kg_index.map_relation_name_to_id = {relation: 0 for relation in self.atomic_dict}
        sub_kg = KnowledgeGraph(sub_graph_edge, sub_kg_index)
        neg_kg = KnowledgeGraph(sub_graph_negation_edge, sub_kg_index)
        return sub_kg, neg_kg

    def deterministic_query(self, index, kg_graph, use_method: str = 'set'):
        """
        Return the answer of an EFO1/EFOX query
        """
        if use_method == 'set':
            answer_set = self.deterministic_query_set(index, kg_graph)
        elif use_method == 'brutal_set':
            answer_set = self.deterministic_query_brutal_set(index, kg_graph)
        elif use_method == 'solver':
            answer_set = self.deterministic_query_solver(index, kg_graph)
        else:
            raise NotImplementedError
        return answer_set

    def deterministic_query_brutal_set(self, index, kg_graph: KnowledgeGraph, skip_predicate: List = None):
        """
        Brutal solve EFOX, by solving EFO1 many times.
        """
        now_term_candidate, free_variable_list = self.construct_now_candidate_set(index, kg_graph)
        sub_kg, neg_kg = self.construct_query_graph(index, skip_predicate)
        candidate_answer_dict, exist_answer = csp_efo1(sub_kg, neg_kg, now_term_candidate, kg_graph)

        def candidate_dict_to_ans(candidate_dict, sub_kg: KnowledgeGraph, neg_kg: KnowledgeGraph, free_variable_list):
            if len(free_variable_list) == 1:
                ans_list = candidate_set_to_ans(candidate_dict)
                return ans_list
            new_free_variable = copy.deepcopy(free_variable_list)
            new_free_variable.sort(key=lambda x: len(candidate_dict[x]))
            enumerate_node = new_free_variable.pop(0)
            new_ans_list = []
            for enumerate_candidate in candidate_dict[enumerate_node]:
                new_candidate_dict = copy.deepcopy(candidate_dict)
                new_candidate_dict[enumerate_node] = {enumerate_candidate}
                sub_ans_dict, sub_exist_ans = csp_efo1(sub_kg, neg_kg, new_candidate_dict, kg_graph)
                sub_ans_list = candidate_dict_to_ans(sub_ans_dict, sub_kg, neg_kg, new_free_variable)
                for sub_ans in sub_ans_list:
                    new_ans_list.append(sub_ans)
            return new_ans_list

        if exist_answer:
            answer_dict_list = candidate_dict_to_ans(candidate_answer_dict, sub_kg, neg_kg, free_variable_list)
            answer_set = set()
            for ans in answer_dict_list:
                new_ans = []
                for free_variable in free_variable_list:
                    new_ans.append(ans[free_variable])
                answer_set.add(tuple(new_ans))
            return answer_set
        else:
            return {}

    def deterministic_query_solver(self, index, kg_graph: KnowledgeGraph, skip_predicate: List = None):
        """
        Solve the query by CSP solver.
        """
        problem = Problem()
        now_term_candidate, free_variable_list = self.construct_now_candidate_set(index, kg_graph)
        sub_kg, neg_kg = self.construct_query_graph(index, skip_predicate)
        for term_name in now_term_candidate:
            problem.addVariable(term_name, list(now_term_candidate[term_name]))
        positive_rels = [rel for (head, rel, tail) in sub_kg.triples]
        neg_rels = [rel for (head, rel, tail) in neg_kg.triples]
        for i, pos_edge in enumerate(sub_kg.triples):
            head, rel_name, tail = pos_edge
            if i == 0:
                problem.addConstraint(lambda x, y: (x, y) in kg_graph.r2ht[positive_rels[0]], (head, tail))
            elif i == 1:
                problem.addConstraint(lambda x, y: (x, y) in kg_graph.r2ht[positive_rels[1]], (head, tail))
            elif i == 2:
                problem.addConstraint(lambda x, y: (x, y) in kg_graph.r2ht[positive_rels[2]], (head, tail))
            elif i == 3:
                problem.addConstraint(lambda x, y: (x, y) in kg_graph.r2ht[positive_rels[3]], (head, tail))
            elif i == 4:
                problem.addConstraint(lambda x, y: (x, y) in kg_graph.r2ht[positive_rels[4]], (head, tail))
            elif i == 5:
                problem.addConstraint(lambda x, y: (x, y) in kg_graph.r2ht[positive_rels[5]], (head, tail))
            elif i == 6:
                problem.addConstraint(lambda x, y: (x, y) in kg_graph.r2ht[positive_rels[6]], (head, tail))
        for i, neg_edge in enumerate(neg_kg.triples):
            head, rel_name, tail = neg_edge
            if i == 0:
                problem.addConstraint(lambda x, y: (x, y) not in kg_graph.r2ht[neg_rels[0]], (head, tail))
            elif i == 1:
                problem.addConstraint(lambda x, y: (x, y) not in kg_graph.r2ht[neg_rels[1]], (head, tail))
            elif i == 2:
                problem.addConstraint(lambda x, y: (x, y) not in kg_graph.r2ht[neg_rels[2]], (head, tail))
        whole_answer = problem.getSolutions()
        free_answer_set = set()
        for answer in whole_answer:
            free_answer_set.add(tuple([answer[free_variable] for free_variable in free_variable_list]))
        return free_answer_set

    def deterministic_query_set(self, index, kg_graph: KnowledgeGraph, skip_relation: List = None,
                                return_full_match: bool = False):
        """
        The skip relation is used in grounding the relation, it can avoid creating new instance of Formula.
        The return full match is used in query sampling, if it is set to True, we use solve_EFO1 as the CSP problem.
        """
        now_term_candidate, free_variable_list = self.construct_now_candidate_set(index, kg_graph)
        sub_kg, neg_kg = self.construct_query_graph(index, skip_relation)
        if len(free_variable_list) == 1 or return_full_match:
            answer_dict, exist_answer = csp_efo1(sub_kg, neg_kg, now_term_candidate, kg_graph)
            if return_full_match:
                to_return_dict = answer_dict if exist_answer else defaultdict(set)
                return to_return_dict
            else:  # We know the free variable has only one element.
                tuple_answer_set = set()
                if exist_answer:
                    for ans in answer_dict[free_variable_list[0]]:
                        tuple_answer_set.add((ans,))
                return tuple_answer_set
        else:
            answer_dict_list, exist_answer = csp_efox(sub_kg, neg_kg, now_term_candidate, kg_graph, free_variable_list)
            tuple_answer_set = set()
            if exist_answer:
                for ans in answer_dict_list:
                    new_ans = []
                    for free_variable in free_variable_list:
                        new_ans.append(ans[free_variable])
                    tuple_answer_set.add(tuple(new_ans))
            return tuple_answer_set

    def deterministic_query_set_with_initialization(self, index, kg_graph: KnowledgeGraph, skip_predicate: List = None,
                                return_full_match: bool = False, initialization: Dict = None):
        """
        Initialization is used to speed up the query sampling process.
        """
        now_term_candidate, free_variable_list = self.construct_now_candidate_set(index, kg_graph)
        if initialization:
            for term_name in initialization:
                now_term_candidate[term_name] = initialization[term_name].intersection(now_term_candidate[term_name])
        sub_kg, neg_kg = self.construct_query_graph(index, skip_predicate)
        if len(free_variable_list) == 1 or return_full_match:
            answer_dict, exist_answer = csp_efo1(sub_kg, neg_kg, now_term_candidate, kg_graph)
            if return_full_match:
                to_return_dict = answer_dict if exist_answer else defaultdict(set)
                return to_return_dict
            else:  # We know the free variable has only one element.
                tuple_answer_set = set()
                if exist_answer:
                    for ans in answer_dict[free_variable_list[0]]:
                        tuple_answer_set.add((ans,))
                return tuple_answer_set
        else:
            answer_dict_list, exist_answer = csp_efox(sub_kg, neg_kg, now_term_candidate, kg_graph, free_variable_list)
            tuple_answer_set = set()
            if exist_answer:
                for ans in answer_dict_list:
                    new_ans = []
                    for free_variable in free_variable_list:
                        new_ans.append(ans[free_variable])
                    tuple_answer_set.add(tuple(new_ans))
            return tuple_answer_set

    @property
    def free_variable_dict(self):
        return {
            k: v for k, v in self.term_dict.items() if v.label == Term.FREE
        }

    @property
    def existential_variable_dict(self):
        return {
            k: v
            for k, v in self.term_dict.items()
            if v.label == Term.EXISTENTIAL
        }

    @property
    def symbol_dict(self):
        return {
            k: v for k, v in self.term_dict.items() if v.label == Term.CONSTANT
        }

    @property
    def is_sentence(self):
        """
        Determine the state of the formula
        A formula is sentence when all variables are quantified
        """
        return len(self.free_variable_dict) == 0

    def lstr(self):
        return self.formula.lstr()

    def get_pyg_graph_list_by_sub_conjunctive_queries(
        self,
    ) -> Tuple[List[Data]]:
        """
        Get the PyG graph from the EFOQuery
        """
        conj_list = transform_to_dnf(self.formula).formulas
        conj_query_list = []
        for conj in conj_list:
            _pyg_list_per_conj = ConjunctiveQuery(conj).get_pyg_graph_list()
            for g in _pyg_list_per_conj:
                g.lstr = self.lstr()
            conj_query_list.append(_pyg_list_per_conj)
        return conj_query_list

    @property
    def num_instances(self):
        num_instances = None
        for k in self.atomic_dict:
            if num_instances is None:
                num_instances = len(self.atomic_dict[k].interp_list)
            assert num_instances == len(self.atomic_dict[k].interp_list), k

        for k in self.symbol_dict:
            assert num_instances == len(self.term_dict[k].interp_list), k

        return num_instances

    @property
    def num_atomicicates(self):
        return self.formula.num_atomics

    @property
    def num_variables(self):
        return len(self.existential_variable_dict) + len(
            self.free_variable_dict
        )


class ConjunctiveQuery(EFOQuery):
    """
    The conjunctive query is directly connected to the graph presentation.
    """

    def __init__(self, formula: Formula) -> None:
        super().__init__(formula)

        assert self.formula.op == "conj"
        assert all(f.op in ["atomic", "neg"] for f in self.formula.formulas)

        # get negation status of all atomics
        self.negative_alstr = []
        for f in self.formula.formulas:
            if f.op == "neg":
                assert f.formula.op == "atomic"
                self.negative_alstr.append(f.formula.lstr())

    def get_pyg_graph_list(self):
        """
        Get the PyG graph from the conjunctive query.
        The output forms a list because there are multiple instances.

        four piece of information are stored in the PyG graph
        say g is a PyG graph

        g.x: the node feature, [#node, 2],
            - the first column is the entity id
            - the second column is the type of the entity,
                - 0 for constant
                - 1 for existential
                - 2 for free
        g.edge_index: the edge index, [#edge, 2]
            - the first column is the head node id
            - the second column is the tail node id
        g.edge_attr: the edge attribute, [#edge, 2]
            - the first column is the relation id
            - the second column is the negative indicator 1 for negated.
        g.num_vars: the number of variables in the query
        """
        pyg_data_list = []
        # iterate samples
        for _instance_index in range(self.num_instances):
            edge_index = []
            edge_attr = []
            x = []

            # node_id
            term_name_to_node_id = {}
            node_id_to_term = {}
            sorted_term = sorted(self.term_dict.keys())
            for i, term_name in enumerate(sorted_term):
                term = self.term_dict[term_name]
                term_name_to_node_id[term_name] = i
                node_id_to_term[i] = term
                if term.label == Term.CONSTANT:
                    x.append([term.interp_list[_instance_index], 0])
                elif term.label == Term.EXISTENTIAL:
                    x.append([0, 1])
                elif term.label == Term.FREE:
                    x.append([0, 2])
                else:
                    raise ValueError(f"Unknown term label {term.label}")

            for alstr, atomic in self.atomic_dict.items():
                head_name = atomic.head.name
                tail_name = atomic.tail.name

                negative_indicator = alstr in self.negative_alstr

                head_id = term_name_to_node_id[head_name]
                tail_id = term_name_to_node_id[tail_name]

                # the graph here does not contain the reverse edge.
                # the edge is added in the dataloader
                edge_index.append([head_id, tail_id])
                edge_attr.append(
                    [atomic.interp_list[_instance_index], negative_indicator]
                )

            x = torch.tensor(x, dtype=torch.long)
            edge_index = (
                torch.tensor(edge_index, dtype=torch.long).t().contiguous()
            )
            edge_attr = torch.tensor(edge_attr, dtype=torch.long)
            data_obj = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
            data_obj.num_vars = torch.sum(x[:, 1] > 0)
            # data_obj.lstr = self.lstr()
            pyg_data_list.append(data_obj)
        return pyg_data_list

    def get_bfs_variable_ordering(self, source_var_name="f"):
        """
        get variable ordering by a topological sort
        """
        visited_vars = set(source_var_name)
        var_name_levels = [[(source_var_name, 0)]]
        while True:
            for var_name, order in var_name_levels[-1]:
                next_var_name_level = []
                for atomic_name in self.term_name2atomic_name_list[var_name]:
                    atomic = self.atomic_dict[atomic_name]
                    for term in atomic.get_terms():
                        if term.label == Term.CONSTANT:
                            continue

                        if term.name not in visited_vars:
                            visited_vars.add(term.name)
                        else:
                            continue

                        next_var_name_level.append((term.name, order + 1))

            if len(next_var_name_level) == 0:
                break
            else:
                var_name_levels.append(next_var_name_level)

        return var_name_levels



def ground_variable(sample_matrix, data_matrix):
    """
    This function does a extremely easy task: the graph contains multi edge but no edge type, M_ij = k means that there
    is k edge form i to j.
    """
    if np.sum(sample_matrix) == 0:
        left_node_num = sample_matrix.shape[0]
        random_candidate = random.sample(list(range(data_matrix.shape[0])), left_node_num)
        return random_candidate, True
    leaf_node = get_matrix_leaf_node(sample_matrix)

    if leaf_node is not None:
        sub_query = remove_matrix_node(sample_matrix, leaf_node)
        sub_answer, sub_exist = ground_variable(sub_query, data_matrix)
        if not sub_exist:
            return None, False
        else:
            if np.sum(sample_matrix[leaf_node]) == 0:  # leaf node don't have out edge
                sub_answer.insert(leaf_node, None)
                adjacency_node = np.where(sample_matrix[:, leaf_node] != 0)[0][0]
                adjacency_ans = sub_answer[adjacency_node]
                leaf_in_edge_num = sample_matrix[adjacency_node][leaf_node]
                if np.max(data_matrix[adjacency_ans]) <= leaf_in_edge_num:
                    return None, False
                leaf_node_ans_list = np.where(data_matrix[adjacency_ans] >= leaf_in_edge_num)[0]
                leaf_node_ans = random.choice(leaf_node_ans_list)
                sub_answer[leaf_node] = leaf_node_ans
                return sub_answer, True
            else:
                sub_answer.insert(leaf_node, None)
                adjacency_node = np.where(sample_matrix[leaf_node] != 0)[0][0]
                adjacency_ans = sub_answer[adjacency_node]
                leaf_out_edge_num = sample_matrix[leaf_node][adjacency_node]
                if np.max(data_matrix[:, adjacency_ans]) < leaf_out_edge_num:
                    return None, False
                leaf_node_ans_list = np.where(data_matrix[:, adjacency_ans] >= leaf_out_edge_num)[0]
                leaf_node_ans = random.choice(leaf_node_ans_list)
                sub_answer[leaf_node] = leaf_node_ans
                return sub_answer, True
    else:
        node_num = sample_matrix.shape[0]
        if node_num == 1:
            random_ans = random.randint(0, data_matrix.shape[0] - 1)
            now_ans = [random_ans]
            return now_ans, True
        elif node_num == 3:
            try_time = 0
            while try_time < 30:
                try_time += 1
                guess_zero = random.randint(0, data_matrix.shape[0] - 1)
                candidate1_set = matrix_pair_filter(0, 1, [guess_zero], sample_matrix, data_matrix)
                candidate2_set = matrix_pair_filter(0, 2, [guess_zero], sample_matrix, data_matrix)
                for candidate1 in candidate1_set:
                    candidate2_by1_set = matrix_pair_filter(1, 2, [candidate1], sample_matrix, data_matrix)
                    candidate2_refined = candidate2_set.intersection(candidate2_by1_set)
                    if candidate2_refined:
                        candidate2 = random.sample(list(candidate2_refined), 1)[0]
                        triangle_answer = [guess_zero, candidate1, candidate2]
                        return triangle_answer, True
            return None, False
        else:
            raise NotImplementedError


def matrix_pair_filter(node1, node2, candidate1_list, sample_matrix, data_matrix):
    candidate2_set = set()
    for candidate1 in candidate1_list:
        if sample_matrix[node1, node2] > 0:
            candidate2_list = np.where(data_matrix[candidate1] >= sample_matrix[node1, node2])[0]
        else:  # sample_matrix[node2, node1] > 0
            candidate2_list = np.where(data_matrix[:, candidate1] >= sample_matrix[node2, node1])[0]
        candidate2_set.update(set(candidate2_list))
    return candidate2_set


def ground_relation(grounded_entity_list: List, query_kg: KnowledgeGraph, data_kg: KnowledgeGraph):
    grounded_relation_dict = {}
    for (head, tail) in query_kg.ht2r:
        inner_relation_list = list(query_kg.ht2r[(head, tail)])
        grounded_head, grounded_tail = grounded_entity_list[head], grounded_entity_list[tail]
        inner_relation_candidate = data_kg.ht2r[(grounded_head, grounded_tail)]
        inner_relation_choices = random.sample(list(inner_relation_candidate), len(inner_relation_list))
        new_grounded_dict = {inner_relation_list[i]: inner_relation_choices[i] for i in range(len(inner_relation_list))}
        grounded_relation_dict.update(new_grounded_dict)
    return grounded_relation_dict


def get_matrix_leaf_node(matrix):
    boolean_matrix = (matrix != 0)
    col_sum, row_sum = np.sum(boolean_matrix, axis=0), np.sum(boolean_matrix, axis=1)
    edge_sum = col_sum + row_sum
    leaf_index_list = np.where(edge_sum == 1)[0]
    if len(leaf_index_list):
        sorted(leaf_index_list, key=lambda x: (np.sum(matrix[x]) + np.sum(matrix[:, x])))
        leaf_node = leaf_index_list[0]
        return leaf_node
    else:
        return None


def remove_matrix_node(matrix, node_index):
    new_matrix = np.delete(matrix, node_index, axis=0)
    new_matrix = np.delete(new_matrix, node_index, axis=1)
    return new_matrix

def csp_efo1(sub_graph: KnowledgeGraph, neg_sub_graph: KnowledgeGraph, now_candidate_set: defaultdict,
             data_graph: KnowledgeGraph):
    if not sub_graph.triples and not neg_sub_graph.triples:
        return now_candidate_set, True
    if len(now_candidate_set) == 1:
        final_node = list(now_candidate_set)[0]
        exist_answer = bool(now_candidate_set[final_node])
        return now_candidate_set, exist_answer
    now_leaf_node, adjacency_node = find_leaf_node(sub_graph, neg_sub_graph, now_candidate_set)
    if now_leaf_node:  # If there exists leaf node in the query graph, always possible to shrink into a sub_problem.
        adjacency_node_set = {adjacency_node}
        answer, exist_answer = cut_node_sub_problem(now_leaf_node, adjacency_node_set, sub_graph, neg_sub_graph,
                                                    now_candidate_set, data_graph)
        return answer, exist_answer
    else:
        before_topology_set = node_filter(sub_graph, now_candidate_set, data_graph)
        topology_filtered_set = topology_filter(sub_graph, neg_sub_graph, before_topology_set, data_graph)
        while before_topology_set != topology_filtered_set:
            before_topology_set = topology_filtered_set
            topology_filtered_set = topology_filter(sub_graph, neg_sub_graph, before_topology_set, data_graph)
        fixed_node, exist_answer = check_candidate_set(topology_filtered_set)
        if not exist_answer:
            return None, False
        if fixed_node:
            adjacency_node_set = set.union(*[sub_graph.h2t[fixed_node], sub_graph.t2h[fixed_node],
                                             neg_sub_graph.h2t[fixed_node], neg_sub_graph.t2h[fixed_node]])
            answer, exist_answer = cut_node_sub_problem(fixed_node, adjacency_node_set, sub_graph, neg_sub_graph,
                                                        now_candidate_set, data_graph)
            return answer, exist_answer
        else:  # Has to take a guess here.
            guess_node = min(now_candidate_set.items(), key=lambda x: len(x[1]))[0]
            collect_guess_ans = defaultdict(set)
            for candidate in now_candidate_set[guess_node]:
                new_candidate_set = deepcopy(now_candidate_set)
                new_candidate_set[guess_node] = {candidate}
                adjacency_node_set = set.union(*[sub_graph.h2t[guess_node], sub_graph.t2h[guess_node],
                                                 neg_sub_graph.h2t[guess_node], neg_sub_graph.t2h[guess_node]])
                answer, exist_answer = cut_node_sub_problem(guess_node, adjacency_node_set, sub_graph, neg_sub_graph,
                                                            new_candidate_set, data_graph)
                if exist_answer:
                    collect_guess_ans[guess_node].add(candidate)
                    for sub_node in answer:
                        collect_guess_ans[sub_node].update(answer[sub_node])
            exist_final_answer = bool(collect_guess_ans[guess_node])
            return collect_guess_ans, exist_final_answer


def csp_efox(sub_graph: KnowledgeGraph, neg_sub_graph: KnowledgeGraph, now_candidate_set: defaultdict,
             data_graph: KnowledgeGraph, free_variable_list: List):
    """
    Returns a list of dict, example:
    [{'f1': 13536, 'f2': 11440}, {'f1': 11441, 'f2': 11440}, {'f1': 7000, 'f2': 11440}]
    """
    if not sub_graph.triples and not neg_sub_graph.triples:
        copy_candidate_set = deepcopy(now_candidate_set)
        for variable_name in now_candidate_set:
            if variable_name not in free_variable_list:
                copy_candidate_set.pop(variable_name)
        if len(copy_candidate_set.keys()) == 0:
            exist_existential_ans = True
            for variable_name in now_candidate_set:
                if not now_candidate_set[variable_name]:
                    exist_existential_ans = False
                    break
            if exist_existential_ans:
                return [{}], True
            else:
                return None, False
        answer_list = candidate_set_to_ans(copy_candidate_set)
        return answer_list, bool(answer_list)
    if len(now_candidate_set) == 1:
        answer_list = candidate_set_to_ans(now_candidate_set)
        return answer_list, bool(answer_list)
    now_leaf_node, adjacency_node = find_leaf_node(sub_graph, neg_sub_graph, now_candidate_set)
    if now_leaf_node:  # If there exists leaf node in the query graph, always possible to shrink into a sub_problem.
        adjacency_node_set = {adjacency_node}
        answer, exist_answer = cut_node_sub_problem_x(now_leaf_node, adjacency_node_set, sub_graph, neg_sub_graph,
                                                      now_candidate_set, data_graph, free_variable_list)
        return answer, exist_answer
    else:
        before_topology_set = node_filter(sub_graph, now_candidate_set, data_graph)
        topology_filtered_set = topology_filter(sub_graph, neg_sub_graph, before_topology_set, data_graph)
        while before_topology_set != topology_filtered_set:
            before_topology_set = topology_filtered_set
            topology_filtered_set = topology_filter(sub_graph, neg_sub_graph, before_topology_set, data_graph)
        guess_node = min(now_candidate_set.items(), key=lambda x: len(x[1]))[0]   # Has to take a guess here.
        collect_guess_ans = []
        for candidate in now_candidate_set[guess_node]:
            new_candidate_set = deepcopy(now_candidate_set)
            new_candidate_set[guess_node] = {candidate}
            adjacency_node_set = set.union(*[sub_graph.h2t[guess_node], sub_graph.t2h[guess_node],
                                             neg_sub_graph.h2t[guess_node], neg_sub_graph.t2h[guess_node]])
            if guess_node in free_variable_list:
                new_free_variable_list = deepcopy(free_variable_list)
                new_free_variable_list.remove(guess_node)
                answer, exist_answer = cut_node_sub_problem_x(guess_node, adjacency_node_set, sub_graph,
                                                              neg_sub_graph,
                                                              new_candidate_set, data_graph, new_free_variable_list)
            else:
                answer, exist_answer = cut_node_sub_problem_x(guess_node, adjacency_node_set, sub_graph,
                                                              neg_sub_graph,
                                                              new_candidate_set, data_graph, free_variable_list)
            if exist_answer:
                for answer_instance in answer:
                    if guess_node in free_variable_list:
                        copy_instance = deepcopy(answer_instance)
                        copy_instance[guess_node] = candidate
                        collect_guess_ans.append(copy_instance)
                    else:
                        collect_guess_ans.append(answer_instance)
        exist_final_answer = bool(collect_guess_ans)
        return collect_guess_ans, exist_final_answer

def candidate_set_to_ans(now_candidate_set):
    if len(now_candidate_set) == 1:
        only_var = list(now_candidate_set.keys())[0]
        ans_list = []
        for candidate in now_candidate_set[only_var]:
            ans_list.append({only_var: candidate})
        return ans_list
    random_key = random.choice(list(now_candidate_set.keys()))
    this_node_candidate = now_candidate_set.pop(random_key)
    sub_ans_list = candidate_set_to_ans(now_candidate_set)
    new_ans_list = []
    for sub_ans in sub_ans_list:
        for candidate in this_node_candidate:
            new_ans = deepcopy(sub_ans)
            new_ans[random_key] = candidate
            new_ans_list.append(new_ans)
    return new_ans_list


def node_filter(sub_graph, now_candidate_set, data_graph):  # negation is useless here.
    for node in sub_graph.node2or:
        for out_edge in sub_graph.node2or[node]:
            now_candidate_set[node] = now_candidate_set[node].intersection(data_graph.r2h[out_edge])
            '''
            if sub_graph.node2or[node][out_edge] > 1:
                for data_node in data_graph.r2h[out_edge]:
                    if data_node in now_candidate_set[node] and data_graph.node2or[data_node][out_edge] < \
                            sub_graph.node2or[node][out_edge]:
                        now_candidate_set[node].remove(data_node)
            '''
    for node in sub_graph.node2ir:
        for in_edge in sub_graph.node2ir[node]:
            now_candidate_set[node] = now_candidate_set[node].intersection(data_graph.r2t[in_edge])
            '''
            if sub_graph.node2ir[node][in_edge] > 1:
                for data_node in data_graph.r2h[in_edge]:
                    if data_node in now_candidate_set[node] and data_graph.node2ir[data_node][in_edge] < \
                            sub_graph.node2ir[node][in_edge]:
                        now_candidate_set[node].remove(data_node)
            '''
    return now_candidate_set


def topology_filter(sub_graph: KnowledgeGraph, neg_sub_graph: KnowledgeGraph, now_candidate_set: defaultdict,
                    data_graph: KnowledgeGraph):
    for node in now_candidate_set:
        adjacency_node_set = set.union(
            *[sub_graph.h2t[node], sub_graph.t2h[node], neg_sub_graph.h2t[node],
              neg_sub_graph.t2h[node]])
        for adjacency_node in adjacency_node_set:
            now_candidate_set, exist_answer = node_pair_filtering(node, adjacency_node, sub_graph, neg_sub_graph,
                                                                  now_candidate_set, data_graph)
            now_candidate_set, exist_answer = node_pair_filtering(adjacency_node, node, sub_graph, neg_sub_graph,
                                                                  now_candidate_set, data_graph)
        """
        for tail_node in sub_graph.h2t[node]:
            inner_relation_list = sub_graph.ht2r[(node, tail_node)]
            topology_filter_set = set.union(*[set.intersection(*[data_graph.tr2h[(data_tail, inner_r)] for inner_r in inner_relation_list]) for data_tail in now_candidate_set[tail_node]])
            now_candidate_set[node] = now_candidate_set[node].intersection(topology_filter_set)
        for head_node in sub_graph.t2h[node]:
            inner_relation_list = sub_graph.ht2r[(head_node, node)]
            topology_filter_set = set.union(*[set.intersection(*[data_graph.hr2t[(data_head, inner_r)] for inner_r in inner_relation_list]) for data_head in now_candidate_set[head_node]])
            now_candidate_set[node] = now_candidate_set[node].intersection(topology_filter_set)
        """
    return now_candidate_set


def node_pair_filtering(now_node, to_change_node, sub_graph: KnowledgeGraph, neg_sub_graph: KnowledgeGraph,
                        now_candidate_set, data_graph: KnowledgeGraph) -> Tuple[defaultdict, bool]:
    """
    Use now node to change to_change node
    """
    node_pair, reverse_node_pair = (now_node, to_change_node), (to_change_node, now_node)
    h2t_relation, t2h_relation = sub_graph.ht2r[node_pair], sub_graph.ht2r[reverse_node_pair]
    h2t_negation, t2h_negation = neg_sub_graph.ht2r[node_pair], neg_sub_graph.ht2r[reverse_node_pair]
    all_successor = set()
    if len(now_candidate_set[now_node]) == data_graph.num_entities:  # Special speed up for whole set.
        if len(h2t_relation) + len(t2h_relation) + len(h2t_negation) + len(t2h_negation) == 1:
            if len(h2t_relation) == 1:
                now_candidate_set[to_change_node] = now_candidate_set[to_change_node].intersection(
                    data_graph.r2t[list(h2t_relation)[0]])
            elif len(t2h_relation) == 1:
                now_candidate_set[to_change_node] = now_candidate_set[to_change_node].intersection(
                    data_graph.r2h[list(t2h_relation)[0]])
            else:
                pass  # Do nothing because it is negation.
            exist_answer = (len(now_candidate_set[to_change_node]) != 0)
            return now_candidate_set, exist_answer
    for candidate_leaf in now_candidate_set[now_node]:
        single_node_successor = set(range(data_graph.num_entities))
        if h2t_relation:
            h2t_constraint = set.intersection(*[data_graph.hr2t[(candidate_leaf, rel)] for rel in h2t_relation])
            single_node_successor = h2t_constraint
        if t2h_relation:
            t2h_constraint = set.intersection(*[data_graph.tr2h[(candidate_leaf, rel)] for rel in t2h_relation])
            single_node_successor = single_node_successor.intersection(t2h_constraint)
        if h2t_negation:
            h2t_negation_exclude = set.union(*[data_graph.hr2t[(candidate_leaf, rel)] for rel in h2t_negation])
            single_node_successor = single_node_successor.difference(h2t_negation_exclude)
        if t2h_negation:
            t2h_negation_exclude = set.union(*[data_graph.tr2h[(candidate_leaf, rel)] for rel in t2h_negation])
            single_node_successor = single_node_successor.difference(t2h_negation_exclude)
        all_successor.update(single_node_successor)
    now_candidate_set[to_change_node] = now_candidate_set[to_change_node].intersection(all_successor)
    exist_answer = (len(now_candidate_set[to_change_node]) != 0)
    return now_candidate_set, exist_answer


def node_pair_correspondence(now_node, to_change_node, sub_graph: KnowledgeGraph, neg_sub_graph: KnowledgeGraph,
                             now_candidate_set, data_graph: KnowledgeGraph):
    """
    We want to find a one-many correspondence from adjacency node to leaf node.
    """
    node_pair, reverse_node_pair = (now_node, to_change_node), (to_change_node, now_node)
    h2t_relation, t2h_relation = sub_graph.ht2r[node_pair], sub_graph.ht2r[reverse_node_pair]
    h2t_negation, t2h_negation = neg_sub_graph.ht2r[node_pair], neg_sub_graph.ht2r[reverse_node_pair]
    correspondece_dict = {}
    for candidate_leaf in now_candidate_set[now_node]:
        single_node_successor = set(range(data_graph.num_entities))
        if h2t_relation:
            h2t_constraint = set.intersection(*[data_graph.hr2t[(candidate_leaf, rel)] for rel in h2t_relation])
            single_node_successor = h2t_constraint
        if t2h_relation:
            t2h_constraint = set.intersection(*[data_graph.tr2h[(candidate_leaf, rel)] for rel in t2h_relation])
            single_node_successor = single_node_successor.intersection(t2h_constraint)
        if h2t_negation:
            h2t_negation_exclude = set.union(*[data_graph.hr2t[(candidate_leaf, rel)] for rel in h2t_negation])
            single_node_successor = single_node_successor.difference(h2t_negation_exclude)
        if t2h_negation:
            t2h_negation_exclude = set.union(*[data_graph.tr2h[(candidate_leaf, rel)] for rel in t2h_negation])
            single_node_successor = single_node_successor.difference(t2h_negation_exclude)
        correspondece_dict[candidate_leaf] = single_node_successor
    return correspondece_dict


def find_leaf_node(sub_graph: KnowledgeGraph, neg_sub_graph: KnowledgeGraph, now_candidate):
    """
    Find a leaf node with least possible candidate.
    """
    return_candidate = [None, None, 0]
    for node in now_candidate:
        adjacency_node_set = set.union(
            *[sub_graph.h2t[node], sub_graph.t2h[node], neg_sub_graph.h2t[node],
              neg_sub_graph.t2h[node]])
        if len(adjacency_node_set) == 1:
            if not return_candidate[0] or len(now_candidate[node]) < return_candidate[2]:
                return_candidate = [node, list(adjacency_node_set)[0], len(now_candidate[node])]
    return return_candidate[0], return_candidate[1]


def kg_remove_node(kg: KnowledgeGraph, node: int):
    remove_kg_triple = [triple for triple in kg.triples if (node != triple[0] and node != triple[2])]
    new_kg = KnowledgeGraph(remove_kg_triple, kg.kgindex)
    return new_kg


def check_candidate_set(candidate_set):
    fixed_node = None
    for node in candidate_set:
        if len(candidate_set[node]) == 0:
            return None, False
        elif len(candidate_set[node]) == 1:
            fixed_node = node
    return fixed_node, True


def cut_node_sub_problem(to_cut_node, adjacency_node_set, sub_graph: KnowledgeGraph,
                         neg_sub_graph: KnowledgeGraph, now_candidate_set, data_graph: KnowledgeGraph):
    new_candidate_set = deepcopy(now_candidate_set)
    all_adj_exist_ans = True
    for adjacency_node in adjacency_node_set:
        new_candidate_set, adj_exist_ans = node_pair_filtering(to_cut_node, adjacency_node, sub_graph, neg_sub_graph,
                                                               new_candidate_set, data_graph)
        all_adj_exist_ans = adj_exist_ans and all_adj_exist_ans
    if not all_adj_exist_ans:
        return None, False
    new_sub_graph, new_sub_neg_graph = kg_remove_node(sub_graph, to_cut_node), \
                                       kg_remove_node(neg_sub_graph, to_cut_node)
    cut_node_candidate_set = new_candidate_set.pop(to_cut_node)
    sub_answer, sub_exist_answer = csp_efo1(new_sub_graph, new_sub_neg_graph, new_candidate_set,
                                            data_graph)
    if sub_exist_answer:
        sub_answer[to_cut_node] = cut_node_candidate_set
        if len(cut_node_candidate_set) != 1:  # In this case, the reason to cut is leaf node, we double check the ans.
            assert len(adjacency_node_set) == 1
            adjacency_node = list(adjacency_node_set)[0]
            extended_answer, exist_answer = node_pair_filtering(adjacency_node, to_cut_node, sub_graph, neg_sub_graph,
                                                                sub_answer, data_graph)
            return extended_answer, exist_answer
        else:
            return sub_answer, True
    else:
        return None, False


def cut_node_sub_problem_x(to_cut_node, adjacency_node_set, sub_graph: KnowledgeGraph, neg_sub_graph: KnowledgeGraph,
                           now_candidate_set, data_graph: KnowledgeGraph, free_variable_list):
    """
    We need to pay attention to whether to_cut_node is in the free_variable_list.
    """
    new_candidate_set = deepcopy(now_candidate_set)
    all_adj_exist_ans = True
    for adjacency_node in adjacency_node_set:
        new_candidate_set, adj_exist_ans = node_pair_filtering(to_cut_node, adjacency_node, sub_graph, neg_sub_graph,
                                                               new_candidate_set, data_graph)
        all_adj_exist_ans = adj_exist_ans and all_adj_exist_ans
    if not all_adj_exist_ans:
        return None, False
    new_sub_graph, new_sub_neg_graph = kg_remove_node(sub_graph, to_cut_node), \
                                       kg_remove_node(neg_sub_graph, to_cut_node)
    cut_node_candidate_set = new_candidate_set.pop(to_cut_node)
    new_free_variable_list = deepcopy(free_variable_list)
    if to_cut_node in free_variable_list:
        new_free_variable_list.remove(to_cut_node)
        if len(adjacency_node_set) == 1 and list(adjacency_node_set)[0] not in free_variable_list:
            new_free_variable_list.append(list(adjacency_node_set)[0])
            cut_node_type = 'cut_free_e'  # A free node is cut, the connected existential node become free
        else:
            cut_node_type = 'cut_free_f'
    else:
        cut_node_type = 'cut_existential_or_constant'
    another_candidate_set = deepcopy(new_candidate_set)
    sub_answer, sub_exist_answer = csp_efox(new_sub_graph, new_sub_neg_graph, new_candidate_set,
                                            data_graph, new_free_variable_list)
    if sub_exist_answer:
        if cut_node_type == 'cut_existential_or_constant':
            return sub_answer, sub_exist_answer
        else:
            assert len(adjacency_node_set) == 1  # This may not right because of fixed point (only one candidate).
            adjacency_node = list(adjacency_node_set)[0]
            correspond_dict = node_pair_correspondence(
                adjacency_node, to_cut_node, sub_graph, neg_sub_graph, another_candidate_set, data_graph)
            new_answer_list = []
            for answer_instance in sub_answer:
                adj_ans = answer_instance[adjacency_node]
                cut_node_instance_candidate = correspond_dict[adj_ans]
                cut_node_instance_set = cut_node_candidate_set.intersection(cut_node_instance_candidate)
                for cut_node_candidate in cut_node_instance_set:
                    new_answer_instance = deepcopy(answer_instance)
                    if cut_node_type == 'cut_free_f':  # Extend the answer, list appending.
                        new_answer_instance[to_cut_node] = cut_node_candidate
                    else:  # Change the answer accordingly.
                        new_answer_instance[to_cut_node] = cut_node_candidate
                        new_answer_instance.pop(adjacency_node)
                    new_answer_list.append(new_answer_instance)
            return new_answer_list, bool(len(new_answer_list))
    else:
        return None, False


