import torch
from tqdm import tqdm
from torch.utils.data import DataLoader
from knovex.utils.dataloader import PyGAADataset, PyGAACollator

train_data_path = "data/test_type0000_EFO3-small_qaa.json"
batch_size = 1
dataset = PyGAADataset(train_data_path)
dataloader = DataLoader(
    dataset.get_datalist_by_lstr(
        ['(r1(s1,f1))&((r2(s2,f2))&(!(r3(f1,f2))))']
    ),
    batch_size=batch_size,
    collate_fn=PyGAACollator(),
    shuffle=True
)
for batch_data in tqdm(dataloader):
    print(1)

print('test')