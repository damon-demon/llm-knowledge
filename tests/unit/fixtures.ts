import type { ModuleData, QuestionData, TopicData } from '../../src/lib/types';

export function makeModule(overrides: Partial<ModuleData> = {}): ModuleData {
  return {
    id: 'transformer',
    name: 'Transformer 架构',
    group: 'foundations',
    order: 3,
    description: 'desc',
    highlights: ['MHA'],
    ...overrides,
  };
}

export function makeQuestion(overrides: Partial<QuestionData> = {}): QuestionData {
  return { id: 'q-1', type: '概念', q: '问题？', a: '答案', ...overrides };
}

export function makeTopic(overrides: Partial<TopicData> = {}): TopicData {
  return {
    id: 'attention-variants',
    folder: 'transformer',
    title: 'MHA / MQA / GQA / MLA',
    module: 'transformer',
    order: 1,
    summary: 's',
    keyPoints: ['a', 'b', 'c'],
    stats: [],
    questions: [makeQuestion({ id: 'q-1' }), makeQuestion({ id: 'q-2' }), makeQuestion({ id: 'q-3' })],
    related: [],
    papers: [],
    reviewed: false,
    updated: new Date('2026-12-01T00:00:00Z'),
    body: '',
    ...overrides,
  };
}
