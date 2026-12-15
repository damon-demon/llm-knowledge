import { describe, expect, it } from 'vitest';
import { buildSite, hasCoding } from '../../src/lib/site-model';
import { makeModule, makeQuestion, makeTopic } from './fixtures';

const modules = [
  makeModule({ id: 'coding', name: '手撕代码', group: 'cross-cutting', order: 21 }),
  makeModule({ id: 'ml-basics', name: 'ML 基础', order: 1 }),
  makeModule({ id: 'transformer', order: 3 }),
];

const codeQ = makeQuestion({ id: 'code-1', type: '手撕' });
const t1 = makeTopic({ id: 't1', module: 'transformer', folder: 'transformer', order: 2 });
const t2 = makeTopic({
  id: 't2',
  module: 'transformer',
  folder: 'transformer',
  order: 1,
  questions: [codeQ, makeQuestion({ id: 'x2' }), makeQuestion({ id: 'x3' })],
});

describe('hasCoding', () => {
  it('is true when a 手撕 question exists', () => {
    expect(hasCoding(t1)).toBe(false);
    expect(hasCoding(t2)).toBe(true);
  });
  it('is also true when the body has a 手撕 section', () => {
    expect(hasCoding(makeTopic({ body: '## 直觉\n\n正文\n\n## 手撕\n\n<AnnotatedCode />' }))).toBe(true);
    expect(hasCoding(makeTopic({ body: '## 直觉\n\n手撕代码见下一节\n\n### 手撕' }))).toBe(false);
  });
});

describe('buildSite', () => {
  const site = buildSite(modules, [t1, t2]);

  it('sorts modules by order and topics by module order then topic order', () => {
    expect(site.modules.map((m) => m.id)).toEqual(['ml-basics', 'transformer', 'coding']);
    expect(site.topics.map((t) => t.id)).toEqual(['t2', 't1']);
  });

  it('groups topics by module, including empty modules', () => {
    expect(site.topicsByModule.get('transformer')?.map((t) => t.id)).toEqual(['t2', 't1']);
    expect(site.topicsByModule.get('ml-basics')).toEqual([]);
  });

  it('aggregates topics with 手撕 questions into the coding module', () => {
    expect(site.codingTopics.map((t) => t.id)).toEqual(['t2']);
    expect(site.moduleHasContent('coding')).toBe(true);
    expect(site.moduleHasContent('ml-basics')).toBe(false);
    expect(site.moduleHasContent('transformer')).toBe(true);
  });

  it('computes module stats; coding counts only 手撕 questions of aggregated topics', () => {
    expect(site.moduleStats('transformer')).toEqual({ topics: 2, questions: 6 });
    expect(site.moduleStats('coding')).toEqual({ topics: 1, questions: 1 });
    expect(site.moduleStats('ml-basics')).toEqual({ topics: 0, questions: 0 });
  });

  it('looks up modules and topics by id and throws on unknown ids', () => {
    expect(site.getModule('transformer').name).toBe('Transformer 架构');
    expect(site.getTopic('t1').id).toBe('t1');
    expect(() => site.getTopic('nope')).toThrow('unknown topic "nope"');
    expect(() => site.getModule('nope')).toThrow('unknown module "nope"');
  });
});
