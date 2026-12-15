import type { GlossaryData } from '../lib/types';

/**
 * 全站缩写表。正文里出现的全大写缩写（至少 2 个大写字母，如 GQA、BF16）必须登记在这里，否则构建失败。
 * 大小写混写的缩写（RoPE、MoE）不强制登记；登记后同样会被标注、列入"本页缩写"。
 * topic 填详解所在的知识点 id，弹出框里会出现"→ 详解"链接（当前页就是该知识点时不显示）。
 */
export const GLOSSARY: GlossaryData = {
  entries: [
    {
      term: 'MHA',
      full: 'Multi-Head Attention',
      zh: '多头注意力',
      desc: '每个 query head 都有自己独立的一组 K/V，KV cache 最大。',
      topic: 'attention-variants',
    },
    {
      term: 'MQA',
      full: 'Multi-Query Attention',
      zh: '多查询注意力',
      desc: '所有 query head 共享同一组 K/V，KV cache 降为 MHA 的 1/H。',
      topic: 'attention-variants',
    },
    {
      term: 'GQA',
      full: 'Grouped-Query Attention',
      zh: '分组查询注意力',
      desc: 'query head 分成 G 组，组内共享一组 K/V，介于 MHA 和 MQA 之间。',
      topic: 'attention-variants',
    },
    {
      term: 'MLA',
      full: 'Multi-head Latent Attention',
      zh: '多头潜在注意力',
      desc: 'DeepSeek-V2 提出：把 K/V 压缩成低秩 latent 向量再缓存。',
      topic: 'attention-variants',
    },
    { term: 'KV', full: 'Key / Value', zh: '键 / 值', desc: '注意力里的键和值；KV cache 指解码时缓存下来的历史 token 的 K、V。' },
    {
      term: 'RoPE',
      full: 'Rotary Position Embedding',
      zh: '旋转位置编码',
      desc: '按位置旋转 Q、K 的各对维度，使注意力分数里的位置信息只以相对位置 m−n 的形式出现。',
      topic: 'rope',
    },
    {
      term: 'PI',
      full: 'Position Interpolation',
      zh: '位置插值',
      desc: '把位置 m 线性压缩成 m/s 再做 RoPE，让扩展后的位置落回训练时见过的角度范围；需要少量微调。',
      topic: 'rope',
    },
    {
      term: 'NTK',
      full: 'Neural Tangent Kernel',
      zh: '神经正切核',
      desc: '分析宽网络训练动态的理论工具。NTK-aware 插值借用它的直觉：改大 RoPE 的 base，高频维度基本不变，低频维度被插值。',
      topic: 'rope',
    },
    {
      term: 'YaRN',
      full: 'Yet another RoPE extensioN method',
      zh: 'YaRN 长度扩展',
      desc: '按每对维度的波长分段插值 RoPE，并给 attention logits 加温度系数，用少量微调扩展上下文长度。',
      topic: 'rope',
    },
    {
      term: 'GPT',
      full: 'Generative Pre-trained Transformer',
      zh: '生成式预训练 Transformer',
      desc: '只有 decoder 的自回归语言模型路线；GPT-J、GPT-NeoX 等开源模型沿用了这个名字。',
    },
    { term: 'TP', full: 'Tensor Parallelism', zh: '张量并行', desc: '把一层内的权重矩阵切分到多张卡上并行计算。' },
    {
      term: 'BF16',
      full: 'bfloat16 (Brain Floating Point)',
      zh: '16 位脑浮点数',
      desc: '16 位浮点格式：8 位指数、7 位尾数，数值范围与 32 位单精度浮点相同、精度更低。',
    },
    {
      term: 'FP32',
      full: '32-bit floating point (single precision)',
      zh: '32 位单精度浮点数',
      desc: '1 位符号、8 位指数、23 位尾数。混合精度训练里用它保存主参数和优化器状态。',
    },
    {
      term: 'HF',
      full: 'Hugging Face',
      zh: 'Hugging Face',
      desc: '开源模型与工具平台，transformers 库的维护方。',
    },
    {
      term: 'FP16',
      full: '16-bit floating point (half precision)',
      zh: '16 位半精度浮点数',
      desc: '1 位符号、5 位指数、10 位尾数。动态范围比 BF16 小，混合精度训练时通常要配合 loss scaling。',
    },
    {
      term: 'ZeRO',
      full: 'Zero Redundancy Optimizer',
      zh: '零冗余优化器',
      desc: '把数据并行中每张卡重复存放的优化器状态、梯度和参数切分到各卡；1、2、3 级依次多切一种。',
      topic: 'zero-fsdp',
    },
    {
      term: 'DDP',
      full: 'Distributed Data Parallel',
      zh: '分布式数据并行',
      desc: '每张卡一份完整模型、各算一部分数据，反向时 all-reduce 梯度，让各卡的参数保持一致。',
      topic: 'zero-fsdp',
    },
    {
      term: 'FSDP',
      full: 'Fully Sharded Data Parallel',
      zh: '全分片数据并行',
      desc: 'PyTorch 对 ZeRO-3 思路的实现：参数、梯度、优化器状态都分片，每层用前 all-gather，反向后 reduce-scatter 梯度。',
      topic: 'zero-fsdp',
    },
    {
      term: 'FSDP1',
      full: 'Fully Sharded Data Parallel, version 1',
      zh: 'FSDP 第一版',
      desc: '把每个 FSDP unit 里的参数拉平、拼成一个一维的 FlatParameter，再等分给各卡。',
      topic: 'zero-fsdp',
    },
    {
      term: 'FSDP2',
      full: 'Fully Sharded Data Parallel, version 2',
      zh: 'FSDP 第二版',
      desc: '接口是 fully_shard：每个参数单独沿第 0 维切成 DTensor，更容易和张量并行组合、冻结部分参数。',
      topic: 'zero-fsdp',
    },
    {
      term: 'HSDP',
      full: 'Hybrid Sharded Data Parallel',
      zh: '混合分片数据并行',
      desc: '节点内做全分片、节点之间复制，用更多的显存换更少的跨节点通信。',
      topic: 'zero-fsdp',
    },
    { term: 'GPU', full: 'Graphics Processing Unit', zh: '图形处理器', desc: '大规模并行的计算芯片，深度学习训练和推理的主力硬件。' },
    { term: 'CPU', full: 'Central Processing Unit', zh: '中央处理器', desc: '通用处理器。训练时可以把放不下的优化器状态或参数卸载到 CPU 内存，用传输带宽换显存。' },
    {
      term: 'CUDA',
      full: 'Compute Unified Device Architecture',
      zh: 'CUDA 计算平台',
      desc: 'NVIDIA 的 GPU 编程平台。一个 CUDA stream 是按顺序执行的 GPU 任务队列，不同 stream 之间可以并行，常用来让通信和计算重叠。',
    },
    {
      term: 'SGD',
      full: 'Stochastic Gradient Descent',
      zh: '随机梯度下降',
      desc: '每一步用一个 mini-batch 的梯度更新参数；带动量的 SGD 还要保存一份梯度的指数加权累积（动量缓冲）。',
    },
  ],
  ignore: ['KB', 'MB', 'GB', 'TB'],
};
