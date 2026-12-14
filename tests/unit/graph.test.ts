import { describe, expect, it } from 'vitest';
import { starLayout, truncate } from '../../src/lib/graph';

describe('starLayout', () => {
  it('returns no points for zero nodes', () => {
    expect(starLayout(0, 0, 0, 10)).toEqual([]);
  });
  it('places a single node straight above the center', () => {
    expect(starLayout(1, 50, 50, 20, 10)).toEqual([{ x: 50, y: 40 }]);
  });
  it('spreads nodes evenly clockwise from the top', () => {
    expect(starLayout(4, 0, 0, 10)).toEqual([
      { x: 0, y: -10 },
      { x: 10, y: 0 },
      { x: 0, y: 10 },
      { x: -10, y: 0 },
    ]);
  });
});

describe('truncate', () => {
  it('keeps short strings', () => {
    expect(truncate('KV cache', 10)).toBe('KV cache');
  });
  it('cuts long strings and appends an ellipsis, counting CJK characters as one', () => {
    expect(truncate('多头注意力机制的变体', 5)).toBe('多头注意…');
  });
});
