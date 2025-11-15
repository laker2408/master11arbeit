# master/samplers/grouped_batch_sampler.py
# -*- coding: utf-8 -*-
from __future__ import annotations
import random
from collections import defaultdict, deque
from typing import Iterator, List, Dict, Any, Optional
from torch.utils.data import Sampler

class GroupedBatchSampler(Sampler[List[int]]):
    """
    按 fid 分组的批采样器：
      - 每个 batch 选择 K 个 fid
      - 每个 fid 采样 M 条样本
      - 因此 batch_size = K * M

    fid 的来源（按优先级）：
      1) dataset.fids  或  dataset.fid_list            # 长度与数据集一致
      2) dataset.get_fid(i)                             # 方法：给索引返回 fid
      3) dataset[i][9]                                  # __getitem__ 的第 10 个返回项（你的 NewPatchDataset）

    注意：
      - 若某个 fid 的样本数量 < M，则会“循环取”（shuffle 后循环补齐），不会报错。
      - 支持 shuffle 与 drop_last。
    """
    def __init__(self,
                 dataset: Any,
                 K: int,
                 M: int,
                 drop_last: bool = True,
                 shuffle: bool = True,
                 seed: Optional[int] = None):
        assert K > 0 and M > 0
        self.dataset = dataset
        self.K = int(K)
        self.M = int(M)
        self.drop_last = bool(drop_last)
        self.shuffle = bool(shuffle)
        self.seed = int(seed if seed is not None else 0)

        # 构建 fid -> indices 映射
        self.fids: List[int] = self._collect_fids(dataset)
        self.groups: Dict[int, List[int]] = defaultdict(list)
        for idx, fid in enumerate(self.fids):
            self.groups[int(fid)].append(idx)

        self.unique_fids: List[int] = list(self.groups.keys())
        if self.shuffle:
            random.Random(self.seed).shuffle(self.unique_fids)

        # 为每个 fid 做一个“循环队列”（迭代时不断取样；不够时重洗）
        self._reset_deques()

        # 预估长度
        total = len(self.fids)
        self._num_per_batch = self.K * self.M
        if self.drop_last:
            self._len = total // self._num_per_batch
        else:
            self._len = (total + self._num_per_batch - 1) // self._num_per_batch

    # --------------- 公共接口 ---------------
    def __len__(self) -> int:
        return self._len

    def __iter__(self) -> Iterator[List[int]]:
        rng = random.Random(self.seed)

        # 每次迭代起点都重置（稳定但有随机性）
        self._reset_deques()

        # fid 顺序
        fid_order = list(self.unique_fids)
        if self.shuffle:
            rng.shuffle(fid_order)

        # 指针：每次从 fid_order 上取 K 个 fid（不足时按 drop_last 处理）
        pos = 0
        produced = 0
        total_batches = len(self)

        while True:
            if pos + self.K <= len(fid_order):
                chosen = fid_order[pos:pos + self.K]
                pos += self.K
            else:
                # 剩余 fid 不足 K
                if self.drop_last or len(fid_order) == 0:
                    break
                # 不丢弃：补齐到 K（从头部补）
                remain = fid_order[pos:]
                need = self.K - len(remain)
                head = fid_order[:min(need, len(fid_order))]
                chosen = remain + head
                pos = len(head)

            # 每个 fid 取 M 个样本索引
            batch: List[int] = []
            for fid in chosen:
                dq = self._deques[fid]
                # 不够时重洗并 refill
                if len(dq) < self.M:
                    self._refill(fid, rng)
                for _ in range(self.M):
                    batch.append(dq.popleft())

            # batch 大小保证为 K*M；若非 drop_last 模式，最后一批也会被补齐
            produced += 1
            yield batch

            if produced >= total_batches:
                break

    # --------------- 内部工具 ---------------
    def _reset_deques(self):
        """为每个 fid 建立一个随机顺序的循环队列。"""
        self._deques: Dict[int, deque] = {}
        rng = random.Random(self.seed + 1337)
        for fid, idxs in self.groups.items():
            buf = list(idxs)
            if self.shuffle:
                rng.shuffle(buf)
            self._deques[fid] = deque(buf)

    def _refill(self, fid: int, rng: random.Random):
        """当队列不够取 M 个时，重洗该 fid 的索引并补充进队列。"""
        buf = list(self.groups[fid])
        if self.shuffle:
            rng.shuffle(buf)
        self._deques[fid].extend(buf)

    @staticmethod
    def _collect_fids(dataset: Any) -> List[int]:
        n = len(dataset)
        # 1) 直接数组
        for attr in ('fids', 'fid_list'):
            if hasattr(dataset, attr):
                arr = getattr(dataset, attr)
                if isinstance(arr, (list, tuple)) and len(arr) == n:
                    return [int(x) for x in arr]

        # 2) getter
        if hasattr(dataset, 'get_fid') and callable(getattr(dataset, 'get_fid')):
            return [int(dataset.get_fid(i)) for i in range(n)]

        # 3) 退路：调用 __getitem__，取第 10 个返回（index=9）
        #    只在构建阶段跑一遍，可能稍慢但可接受
        fids: List[int] = []
        for i in range(n):
            try:
                item = dataset[i]
                fid = int(item[9])
            except Exception:
                # 如果取不到，就退化为“每个样本独立的 fid”，相当于关闭分组效果
                fid = i
            fids.append(fid)
        return fids
