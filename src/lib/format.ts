/** YAML 日期（UTC 零点）→ 'YYYY-MM' */
export function formatMonth(d: Date): string {
  return `${d.getUTCFullYear()}-${String(d.getUTCMonth() + 1).padStart(2, '0')}`;
}
