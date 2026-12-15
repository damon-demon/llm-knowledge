/** YAML 日期（UTC 零点）→ 'YYYY-MM' */
export function formatMonth(d: Date): string {
  return `${d.getUTCFullYear()}-${String(d.getUTCMonth() + 1).padStart(2, '0')}`;
}

const BYTE_UNITS = ['B', 'KiB', 'MiB', 'GiB', 'TiB'];

/** 536870912 → '512 MiB'；1.5 GiB → '1.5 GiB'。按 1024 进位，最多保留 1 位小数 */
export function formatBytes(bytes: number): string {
  let v = bytes;
  let u = 0;
  while (v >= 1024 && u < BYTE_UNITS.length - 1) {
    v /= 1024;
    u++;
  }
  let r = Number(v.toFixed(1));
  if (r >= 1024 && u < BYTE_UNITS.length - 1) {
    r = Number((v / 1024).toFixed(1));
    u++;
  }
  return `${r} ${BYTE_UNITS[u]}`;
}
