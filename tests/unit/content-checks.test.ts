import { describe, expect, it } from 'vitest';
import { checkContent, folderOf } from '../../src/lib/content-checks';
import { makeModule, makeQuestion, makeTopic } from './fixtures';

const today = new Date(2026, 11, 14); // 本地时间 2026-12-14

describe('folderOf', () => {
  it('returns the parent folder name of a topic file', () => {
    expect(folderOf('src/content/topics/transformer/attention-variants.mdx')).toBe('transformer');
  });
  it('returns empty string when path is missing', () => {
    expect(folderOf(undefined)).toBe('');
  });
});

describe('checkContent', () => {
  it('accepts valid content', () => {
    expect(checkContent({ modules: [makeModule()], topics: [makeTopic()], today })).toEqual([]);
  });

  it('rejects duplicate module ids and reserved ids', () => {
    const errors = checkContent({
      modules: [makeModule(), makeModule(), makeModule({ id: 'quiz' })],
      topics: [],
      today,
    });
    expect(errors).toContain('module "transformer": duplicate id');
    expect(errors).toContain('module "quiz": id is reserved');
  });

  it('rejects unknown module and folder mismatch', () => {
    const errors = checkContent({
      modules: [makeModule()],
      topics: [makeTopic({ module: 'nope', folder: 'transformer' })],
      today,
    });
    expect(errors).toContain('topic "attention-variants": module "nope" does not exist');
    expect(errors).toContain('topic "attention-variants": file is in folder "transformer" but module is "nope"');
  });

  it('rejects missing or self related topics', () => {
    const errors = checkContent({
      modules: [makeModule()],
      topics: [makeTopic({ related: ['attention-variants', 'rope'] })],
      today,
    });
    expect(errors).toContain('topic "attention-variants": related contains itself');
    expect(errors).toContain('topic "attention-variants": related topic "rope" does not exist');
  });

  it('rejects question ids reused across topics', () => {
    const a = makeTopic({ id: 'a', questions: [makeQuestion({ id: 'dup' }), makeQuestion({ id: 'a2' }), makeQuestion({ id: 'a3' })] });
    const b = makeTopic({ id: 'b', questions: [makeQuestion({ id: 'dup' }), makeQuestion({ id: 'b2' }), makeQuestion({ id: 'b3' })] });
    const errors = checkContent({ modules: [makeModule()], topics: [a, b], today });
    expect(errors).toContain('topic "b": question id "dup" already used in topic "a"');
  });

  it('rejects reserved topic ids', () => {
    const errors = checkContent({ modules: [makeModule()], topics: [makeTopic({ id: 'search' })], today });
    expect(errors).toContain('topic "search": id is reserved');
  });

  it('rejects updated dates in the future but accepts today', () => {
    const ok = checkContent({ modules: [makeModule()], topics: [makeTopic({ updated: new Date('2026-12-14T00:00:00Z') })], today });
    expect(ok).toEqual([]);
    const bad = checkContent({ modules: [makeModule()], topics: [makeTopic({ updated: new Date('2026-12-15T00:00:00Z') })], today });
    expect(bad).toContain('topic "attention-variants": updated date 2026-12-15 is in the future');
  });
});
