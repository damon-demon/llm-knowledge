import { buildIndex, glossaryId, proseOf, unknownAbbreviations } from './glossary';
import { RESERVED_IDS, type GlossaryData, type ModuleData, type TopicData } from './types';

export interface CheckInput {
  modules: ModuleData[];
  topics: TopicData[];
  today: Date;
}

/** 'src/content/topics/transformer/x.mdx' → 'transformer' */
export function folderOf(filePath: string | undefined): string {
  if (!filePath) return '';
  const parts = filePath.split(/[\\/]/);
  return parts.length >= 2 ? parts[parts.length - 2] : '';
}

/** YAML 日期是 UTC 零点；today 取本地日历日。两者都折算成"日历日"再比较。 */
function yamlDay(d: Date): number {
  return Date.UTC(d.getUTCFullYear(), d.getUTCMonth(), d.getUTCDate());
}
function localDay(d: Date): number {
  return Date.UTC(d.getFullYear(), d.getMonth(), d.getDate());
}
function isoDay(d: Date): string {
  return d.toISOString().slice(0, 10);
}

export function checkContent({ modules, topics, today }: CheckInput): string[] {
  const errors: string[] = [];

  const moduleIds = new Set<string>();
  for (const m of modules) {
    if (moduleIds.has(m.id)) errors.push(`module "${m.id}": duplicate id`);
    if (RESERVED_IDS.includes(m.id)) errors.push(`module "${m.id}": id is reserved`);
    moduleIds.add(m.id);
  }

  const byId = new Map(topics.map((t) => [t.id, t]));
  const questionOwner = new Map<string, string>();

  for (const t of topics) {
    if (RESERVED_IDS.includes(t.id)) errors.push(`topic "${t.id}": id is reserved`);
    if (!moduleIds.has(t.module)) errors.push(`topic "${t.id}": module "${t.module}" does not exist`);
    if (t.folder !== t.module) {
      errors.push(`topic "${t.id}": file is in folder "${t.folder}" but module is "${t.module}"`);
    }
    for (const r of t.related) {
      if (r === t.id) errors.push(`topic "${t.id}": related contains itself`);
      else if (!byId.has(r)) errors.push(`topic "${t.id}": related topic "${r}" does not exist`);
      // 相关链接必须双向：A 列了 B，B 也要列 A
      else if (!byId.get(r)!.related.includes(t.id)) errors.push(`topic "${t.id}": related topic "${r}" does not link back — add "${t.id}" to its related`);
    }
    for (const q of t.questions) {
      const owner = questionOwner.get(q.id);
      if (owner) errors.push(`topic "${t.id}": question id "${q.id}" already used in topic "${owner}"`);
      else questionOwner.set(q.id, t.id);
    }
    for (const p of t.papers) {
      if (p.url !== undefined && !/^https?:\/\//.test(p.url)) {
        errors.push(`topic "${t.id}": paper "${p.title}" url must start with http:// or https://`);
      }
    }
    // 这些字段按纯文本渲染（标题、卡片、导语、meta description、统计卡），$ 和反引号会原样显示
    const plain: [string, string][] = [
      ['title', t.title],
      ['summary', t.summary],
      ...t.stats.map((s, i): [string, string] => [`stats[${i}].label`, s.label]),
      ...t.stats.map((s, i): [string, string] => [`stats[${i}].value`, s.value]),
    ];
    for (const [field, text] of plain) {
      if (/[$`]/.test(text)) {
        errors.push(`topic "${t.id}": ${field} is plain text — no $ math or backticks (they show literally on the page, cards and meta description)`);
      }
    }
    if (yamlDay(t.updated) > localDay(today)) {
      errors.push(`topic "${t.id}": updated date ${isoDay(t.updated)} is in the future`);
    }
  }

  return errors;
}

/** 缩写表自身是否合法，以及每个知识点里有没有未登记的全大写缩写（论文标题不查） */
export function checkGlossary(glossary: GlossaryData, topics: TopicData[]): string[] {
  const errors: string[] = [];
  const topicIds = new Set(topics.map((t) => t.id));
  const ignore = new Set(glossary.ignore);
  const terms = new Set<string>();
  const ids = new Map<string, string>();

  for (const e of glossary.entries) {
    const name = `glossary "${e.term}"`;
    if (terms.has(e.term)) errors.push(`${name}: duplicate term`);
    terms.add(e.term);
    const id = glossaryId(e.term);
    const other = ids.get(id);
    if (other !== undefined && other !== e.term) errors.push(`${name}: id "${id}" collides with "${other}"`);
    ids.set(id, e.term);
    for (const field of ['term', 'full', 'zh', 'desc'] as const) {
      if (!e[field].trim()) errors.push(`${name}: ${field} is empty`);
      if (field !== 'term' && /[$`]/.test(e[field])) {
        errors.push(`${name}: ${field} is plain text — no $ math or backticks (they show literally in the popover and the glossary list)`);
      }
    }
    if (e.topic !== undefined && !topicIds.has(e.topic)) errors.push(`${name}: topic "${e.topic}" does not exist`);
    if (ignore.has(e.term)) errors.push(`${name}: also listed in ignore`);
  }

  const index = buildIndex(glossary);
  for (const t of topics) {
    const texts = [
      t.title,
      t.summary,
      ...t.stats.map((s) => s.label),
      ...t.keyPoints,
      ...t.questions.flatMap((q) => [q.q, q.a]),
      t.body,
    ];
    const unknown = new Set(texts.flatMap((s) => unknownAbbreviations(proseOf(s), index)));
    for (const a of unknown) {
      errors.push(`topic "${t.id}": abbreviation "${a}" is not in the glossary — add it to entries in src/data/glossary.ts, or to ignore if it needs no explanation (code and math are not checked)`);
    }
  }
  return errors;
}
