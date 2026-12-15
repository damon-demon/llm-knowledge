import { getCollection } from 'astro:content';
import { checkContent, checkGlossary, folderOf } from './content-checks';
import { GLOSSARY } from '../data/glossary';
import { buildSite, type Site } from './site-model';
import type { ModuleData, TopicData } from './types';

let cached: Promise<Site> | undefined;

/** 构建期读取全部内容并校验。任何页面都通过它拿数据；结果在一次构建内缓存。 */
export function loadSite(): Promise<Site> {
  cached ??= load();
  return cached;
}

async function load(): Promise<Site> {
  const moduleEntries = await getCollection('modules');
  const topicEntries = await getCollection('topics');
  const modules: ModuleData[] = moduleEntries.map((e) => ({ ...e.data, id: e.id }));
  const topics: TopicData[] = topicEntries.map((e) => ({
    ...e.data,
    id: e.id,
    folder: folderOf(e.filePath),
    body: e.body ?? '',
  }));
  const errors = [...checkContent({ modules, topics, today: new Date() }), ...checkGlossary(GLOSSARY, topics)];
  if (errors.length > 0) {
    throw new Error(`内容校验失败：\n${errors.map((e) => `  - ${e}`).join('\n')}`);
  }
  return buildSite(modules, topics);
}
