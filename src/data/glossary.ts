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
    },
    { term: 'TP', full: 'Tensor Parallelism', zh: '张量并行', desc: '把一层内的权重矩阵切分到多张卡上并行计算。' },
    {
      term: 'BF16',
      full: 'bfloat16 (Brain Floating Point)',
      zh: '16 位脑浮点数',
      desc: '16 位浮点格式：8 位指数、7 位尾数，数值范围与 32 位单精度浮点相同、精度更低。',
    },
  ],
  ignore: ['KB', 'MB', 'GB', 'TB'],
};
