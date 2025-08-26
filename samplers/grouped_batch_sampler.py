# -*- coding: utf-8 -*-
import random
from collections import defaultdict
from torch.utils.data import Sampler

class GroupedBatchSampler(Sampler[list[int]]):
    """
    每个 batch 选 K 个 feature（fid），每个 feature 取 M 条样本（不同 after_i）。
    这样一个 batch 内同一 feature 就有多正样本，便于 hard/medium-positive 挖掘。
    """
    def __init__(self, dataset, K=32, M=2, drop_last=True, shuffle=True, seed=0):
        super().__init__(data_source=None)
        self.ds = dataset
        self.K, self.M = int(K), int(M)
        self.drop_last, self.shuffle = drop_last, shuffle
        self.rng = random.Random(seed)

        # fid -> indices（同一 feature 的样本索引）
        self.fid2idx = defaultdict(list)
        for idx, (feat_dir, _, _) in enumerate(self.ds.items):
            fid = self.ds.feat2id[feat_dir]
            self.fid2idx[fid].append(idx)

        self.fids = list(self.fid2idx.keys())

    def __iter__(self):
        fids = self.fids[:]
        if self.shuffle:
            self.rng.shuffle(fids)
        for s in range(0, len(fids), self.K):
            batch_fids = fids[s:s+self.K]
            if len(batch_fids) < self.K and self.drop_last:
                continue
            batch = []
            for fid in batch_fids:
                idxs = self.fid2idx[fid][:]
                if self.shuffle:
                    self.rng.shuffle(idxs)
                if len(idxs) >= self.M:
                    pick = idxs[:self.M]
                else:
                    # 不足 M：带放回采样
                    pick = [idxs[i % len(idxs)] for i in range(self.M)]
                batch.extend(pick)
            yield batch

    def __len__(self):
        # 近似值（不影响 DataLoader 正常工作）
        return len(self.fids) // self.K
