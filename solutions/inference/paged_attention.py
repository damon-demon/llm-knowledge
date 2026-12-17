"""PagedAttention 的 KV 块分配器和按块表读 K、V 的 decode attention，单头，NumPy。
显存切成大小相同的物理块，每块放 block_size 个 token 的 K、V；每个序列有一张块表，第 j 项是它第 j 个逻辑块所在的物理块。
fork 让子序列照抄块表、引用计数加 1；往引用计数大于 1 的块里写之前先复制一份（写时复制）。
paged-attention 页的图走的是同一串事件，块表和图里一样。"""
import numpy as np

from attention_basics import sdpa


# @region:main
class BlockAllocator:
    def __init__(self, num_blocks, block_size, d):
        # @step:1 显存切成 num_blocks 个物理块，K、V 各一个池；空闲块按编号从小到大取
        self.block_size = block_size
        self.k_pool = np.zeros((num_blocks, block_size, d))
        self.v_pool = np.zeros((num_blocks, block_size, d))
        self.free_blocks = list(range(num_blocks))
        self.ref = [0] * num_blocks
        self.tables = {}
        self.lens = {}

    def _take(self):
        if not self.free_blocks:
            raise MemoryError("out of KV blocks")  # 真实系统在这里抢占：换出到 CPU 或丢掉以后重算
        b = self.free_blocks.pop(0)
        self.ref[b] = 1
        return b

    def _write(self, seq, k_t, v_t):
        b = self.tables[seq][self.lens[seq] // self.block_size]
        o = self.lens[seq] % self.block_size
        self.k_pool[b, o], self.v_pool[b, o] = k_t, v_t
        self.lens[seq] += 1

    def allocate(self, seq, k, v):
        # @step:2 prefill：提示的 L 个 token 占 ⌈L / B⌉ 块，最后一块没填满的槽留给以后的 token
        self.tables[seq] = [self._take() for _ in range(-(-len(k) // self.block_size))]
        self.lens[seq] = 0
        for k_t, v_t in zip(k, v):
            self._write(seq, k_t, v_t)

    def append_token(self, seq, k_t, v_t):
        # @step:3 decode：最后一块满了才分新块；最后一块还被别的序列共用时，先复制一份再写
        table = self.tables[seq]
        if self.lens[seq] % self.block_size == 0:
            table.append(self._take())
        elif self.ref[table[-1]] > 1:
            # ⚠️ 只复制这一块：前面填满的块以后不会再写，一直共用；原来的块引用计数减 1，减到 1 以后剩下的那个序列直接写
            new = self._take()
            self.k_pool[new] = self.k_pool[table[-1]]  # @hl:cow
            self.v_pool[new] = self.v_pool[table[-1]]
            self.ref[table[-1]] -= 1
            table[-1] = new
        self._write(seq, k_t, v_t)

    def fork(self, parent, child):
        # @step:4 并行采样、beam search：子序列照抄父序列的块表，块不复制，引用计数加 1
        self.tables[child] = list(self.tables[parent])
        self.lens[child] = self.lens[parent]
        for b in self.tables[child]:
            self.ref[b] += 1  # @hl:shared

    def free(self, seq):
        # @step:5 序列结束：每块引用计数减 1，减到 0 的块回到空闲列表
        for b in self.tables.pop(seq):
            self.ref[b] -= 1
            if self.ref[b] == 0:
                self.free_blocks.append(b)
        del self.lens[seq]


def paged_attention(q, k_pool, v_pool, block_table, seq_len):
    # @step:6 decode：按块表把这个序列的 K、V 一块一块取出来，只要前 seq_len 个 token，结果和连续存放时一样
    k = k_pool[block_table].reshape(-1, k_pool.shape[-1])[:seq_len]  # @hl:table
    v = v_pool[block_table].reshape(-1, v_pool.shape[-1])[:seq_len]
    # 💡 真实的 kernel 不拼出连续的 K、V，而是按块表直接去读每一块（2309.06180 §5.1 让一个 warp 读一块）
    return sdpa(q, k, v)
# @endregion
