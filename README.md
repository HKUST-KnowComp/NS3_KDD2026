# A Neural Graph Database Engine

This repo is based on pyg. Supports various fundamental infra to faciliate
the research in neural graph databases.

## Dependency

We use `poerty` to manage the package

To install poetry

```
curl -sSL https://install.python-poetry.org | python3 -
```

To install packages
```
poetry install
```

If your `poetry.lock` file is too old, use this.
```
poetry update --lock
```

Currently, we don't track the `poetry.lock` file in the early development stage

## Functionality 

### Query language and benchmark
1. Tree Form queries (BetaE benchmark, EFO1 benchmark)
2. EFO1 queires (Real EFO1 benchmark)
2. EFOk queires ( EFOk-CQA benchmark)

Support sample queries from EFOk query language.

## Neural complex query answering models

### Nueral Search models
1. CQA (Beam and Learning)
2. QTO
3. FIT

### GNN models
1. LMPNN


### Embedding models
1. BetaE
2. LogicE
3. ConE
4. FuzzQE
5. WFRE






