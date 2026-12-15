import { describe, expect, it } from 'vitest';
import { kvCacheBytes } from '../../src/lib/kv-cache';

describe('kvCacheBytes', () => {
  it('counts K and V for every layer, KV head, dimension, token and batch item', () => {
    // Llama 3 8B：32 层、8 个 KV head、d_h = 128、BF16；4K token、batch 1 → 512 MiB
    expect(kvCacheBytes({ layers: 32, kvHeads: 8, headDim: 128, tokens: 4096, batch: 1, bytesPerValue: 2 })).toBe(2 ** 29);
    expect(kvCacheBytes({ layers: 1, kvHeads: 1, headDim: 1, tokens: 1, batch: 3, bytesPerValue: 2 })).toBe(12);
  });
});
