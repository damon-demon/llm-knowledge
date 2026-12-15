export interface KvCacheConfig {
  layers: number;
  /** KV head 个数（MHA 等于 query head 数，GQA 为组数 G，MQA 为 1） */
  kvHeads: number;
  headDim: number;
  tokens: number;
  batch: number;
  /** 每个数占几个字节：BF16 / FP16 为 2 */
  bytesPerValue: number;
}

/** KV cache 字节数 = 2（K 和 V）· L · n_kv · d_h · T · B · bytes */
export function kvCacheBytes(c: KvCacheConfig): number {
  return 2 * c.layers * c.kvHeads * c.headDim * c.tokens * c.batch * c.bytesPerValue;
}
