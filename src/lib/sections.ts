export interface SectionDef {
  title: string;
  key: string;
  n: string;
}

export const OVERVIEW: SectionDef = { title: '速览', key: 'overview', n: '00' };
export const BODY_SECTIONS: readonly SectionDef[] = [
  { title: '直觉', key: 'intuition', n: '01' },
  { title: '图示', key: 'visual', n: '02' },
  { title: '推导', key: 'derivation', n: '03' },
  { title: '手撕', key: 'implementation', n: '04' },
];
export const INTERVIEW: SectionDef = { title: '面试追问', key: 'interview', n: '05' };
export const REFERENCES: SectionDef = { title: '论文', key: 'references', n: '06' };

export interface TocItem {
  id: string;
  title: string;
  n: string | null;
}

export function formatLabel(s: SectionDef): string {
  return `${s.n} // ${s.key}`;
}

export function findSection(title: string): SectionDef | undefined {
  return BODY_SECTIONS.find((s) => s.title === title.trim());
}

export function sectionLabel(title: string): string | null {
  const s = findSection(title);
  return s ? formatLabel(s) : null;
}
