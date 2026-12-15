import { CODING_MODULE, type ModuleData, type TopicData } from './types';

export interface ModuleStats {
  topics: number;
  questions: number;
}

export interface Site {
  modules: ModuleData[];
  topics: TopicData[];
  topicsByModule: Map<string, TopicData[]>;
  /** coding 模块之外、含"手撕"题的知识点，在 coding 模块页汇总展示 */
  codingTopics: TopicData[];
  moduleHasContent(id: string): boolean;
  moduleStats(id: string): ModuleStats;
  getModule(id: string): ModuleData;
  getTopic(id: string): TopicData;
}

/** 含手撕：有"手撕"题，或正文里有 `## 手撕` 一节 */
export function hasCoding(t: TopicData): boolean {
  return t.questions.some((q) => q.type === '手撕') || /^##[ \t]+手撕[ \t]*$/m.test(t.body);
}

export function buildSite(modules: ModuleData[], topics: TopicData[]): Site {
  const mods = [...modules].sort((a, b) => a.order - b.order);
  const modIndex = new Map(mods.map((m, i) => [m.id, i]));
  const sorted = [...topics].sort(
    (a, b) =>
      (modIndex.get(a.module) ?? 0) - (modIndex.get(b.module) ?? 0) ||
      a.order - b.order ||
      a.id.localeCompare(b.id),
  );

  const topicsByModule = new Map<string, TopicData[]>(mods.map((m) => [m.id, []]));
  for (const t of sorted) topicsByModule.get(t.module)?.push(t);

  const codingTopics = sorted.filter((t) => t.module !== CODING_MODULE && hasCoding(t));
  const modById = new Map(mods.map((m) => [m.id, m]));
  const topicById = new Map(sorted.map((t) => [t.id, t]));

  function moduleStats(id: string): ModuleStats {
    const own = topicsByModule.get(id) ?? [];
    let topicsCount = own.length;
    let questions = own.reduce((n, t) => n + t.questions.length, 0);
    if (id === CODING_MODULE) {
      topicsCount += codingTopics.length;
      questions += codingTopics.reduce((n, t) => n + t.questions.filter((q) => q.type === '手撕').length, 0);
    }
    return { topics: topicsCount, questions };
  }

  return {
    modules: mods,
    topics: sorted,
    topicsByModule,
    codingTopics,
    moduleHasContent: (id) => moduleStats(id).topics > 0,
    moduleStats,
    getModule(id) {
      const m = modById.get(id);
      if (!m) throw new Error(`unknown module "${id}"`);
      return m;
    },
    getTopic(id) {
      const t = topicById.get(id);
      if (!t) throw new Error(`unknown topic "${id}"`);
      return t;
    },
  };
}
