import { describe, expect, it } from 'vitest';
import { createDeck, flattenQuestions, groupByType, matchesFilter, shuffle } from '../../src/lib/quiz';
import { makeQuestion, makeTopic } from './fixtures';

function seeded(seed: number): () => number {
  // mulberry32
  let a = seed;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

describe('flattenQuestions', () => {
  it('attaches topic and module info to each question', () => {
    const t = makeTopic({ id: 'gqa', title: 'GQA', module: 'transformer' });
    const qs = flattenQuestions([t]);
    expect(qs).toHaveLength(3);
    expect(qs[0]).toMatchObject({ id: 'q-1', topicId: 'gqa', topicTitle: 'GQA', moduleId: 'transformer' });
  });
});

describe('matchesFilter', () => {
  const item = { moduleId: 'transformer', type: '计算', text: 'kv cache 显存 gqa' };
  it('treats empty filters as match-all', () => {
    expect(matchesFilter(item, {})).toBe(true);
    expect(matchesFilter(item, { modules: [], types: [], query: '  ' })).toBe(true);
  });
  it('filters by module and type', () => {
    expect(matchesFilter(item, { modules: ['transformer'] })).toBe(true);
    expect(matchesFilter(item, { modules: ['inference'] })).toBe(false);
    expect(matchesFilter(item, { types: ['概念', '计算'] })).toBe(true);
    expect(matchesFilter(item, { types: ['手撕'] })).toBe(false);
  });
  it('matches the query case-insensitively', () => {
    expect(matchesFilter(item, { query: 'GQA' })).toBe(true);
    expect(matchesFilter(item, { query: '显存' })).toBe(true);
    expect(matchesFilter(item, { query: 'rope' })).toBe(false);
  });
});

describe('groupByType', () => {
  it('groups in canonical type order and drops empty groups', () => {
    const qs = [makeQuestion({ id: 'a', type: '手撕' }), makeQuestion({ id: 'b', type: '概念' }), makeQuestion({ id: 'c', type: '手撕' })];
    const groups = groupByType(qs);
    expect(groups.map((g) => g.type)).toEqual(['概念', '手撕']);
    expect(groups[1].questions.map((q) => q.id)).toEqual(['a', 'c']);
  });
});

describe('shuffle', () => {
  it('returns a permutation without mutating the input', () => {
    const input = [1, 2, 3, 4, 5, 6];
    const out = shuffle(input, seeded(1));
    expect([...out].sort()).toEqual(input);
    expect(input).toEqual([1, 2, 3, 4, 5, 6]);
  });
  it('is deterministic for a given rng', () => {
    expect(shuffle([1, 2, 3, 4, 5], seeded(7))).toEqual(shuffle([1, 2, 3, 4, 5], seeded(7)));
  });
});

describe('createDeck', () => {
  it('yields every item exactly once and then null', () => {
    const deck = createDeck(['a', 'b', 'c', 'd'], seeded(3));
    expect(deck.total).toBe(4);
    const seen: string[] = [];
    for (let x = deck.next(); x !== null; x = deck.next()) seen.push(x);
    expect([...seen].sort()).toEqual(['a', 'b', 'c', 'd']);
    expect(deck.position).toBe(4);
    expect(deck.next()).toBeNull();
  });
  it('tracks the position of the current card', () => {
    const deck = createDeck([1, 2, 3]);
    expect(deck.position).toBe(0);
    deck.next();
    expect(deck.position).toBe(1);
  });
});
