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
  ],
  ignore: ['KB', 'MB', 'GB', 'TB'],
};
