/** 把站内路径拼到 base 上。path 不要以 / 开头也没关系。 */
export function joinBase(base: string, path = ''): string {
  const b = base.endsWith('/') ? base : `${base}/`;
  return b + path.replace(/^\/+/, '');
}

/** 站内链接必须经过这里，保证部署在 /<repo>/ 子路径时也正确。 */
export function withBase(path = ''): string {
  return joinBase(import.meta.env.BASE_URL, path);
}
