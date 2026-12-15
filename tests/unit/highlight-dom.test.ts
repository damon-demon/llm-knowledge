// @vitest-environment jsdom
import { beforeAll, beforeEach, describe, expect, it } from 'vitest';
import { initHighlight } from '../../src/components/viz/highlight';

function pd(el: Element, pointerType: string) {
  const e = new Event('pointerdown', { bubbles: true }) as Event & { pointerType: string };
  e.pointerType = pointerType;
  el.dispatchEvent(e);
}
const click = (el: Element, detail = 1) => el.dispatchEvent(new MouseEvent('click', { bubbles: true, detail }));
const tap = (el: Element) => {
  pd(el, 'touch');
  click(el);
};
const kvs = () => [...document.querySelectorAll('[data-hl="kv"]')];
const anyOn = () => kvs().some((el) => el.hasAttribute('data-hl-on'));

beforeAll(() => {
  if (!globalThis.CSS) (globalThis as any).CSS = {};
  if (!CSS.escape) CSS.escape = (s: string) => s;
  initHighlight();
});

beforeEach(() => {
  // 先点一次空白处，清掉上一个用例留下的高亮状态
  document.body.innerHTML = `
    <div id="blank"></div>
    <svg><rect id="a" data-hl="kv"></rect></svg>
    <span id="b" data-hl="kv">x</span>
    <p id="c" data-hl="kv"><button id="btn" type="button">go</button></p>
    <span data-hl="other" id="o">o</span>`;
  document.documentElement.removeAttribute('data-hl-active');
  tap(document.getElementById('blank')!);
  document.querySelectorAll('[data-hl-on]').forEach((el) => el.removeAttribute('data-hl-on'));
});

describe('linked highlight DOM', () => {
  it('(a) touch tap toggles every same-key element and html flag', () => {
    const a = document.getElementById('b')!;
    tap(a);
    expect(kvs().every((el) => el.hasAttribute('data-hl-on'))).toBe(true);
    expect(document.documentElement.hasAttribute('data-hl-active')).toBe(true);
    tap(a);
    expect(anyOn()).toBe(false);
    expect(document.documentElement.hasAttribute('data-hl-active')).toBe(false);
  });

  it('(b) mouse pointerdown + click changes nothing', () => {
    const a = document.getElementById('b')!;
    pd(a, 'mouse');
    click(a);
    expect(anyOn()).toBe(false);
  });

  it('(c) click with no pointerdown (keyboard, detail 0) changes nothing', () => {
    click(document.getElementById('b')!, 0);
    expect(anyOn()).toBe(false);
  });

  it('(d) touch tap on a button inside [data-hl] is ignored', () => {
    tap(document.getElementById('btn')!);
    expect(anyOn()).toBe(false);
  });

  it('(e) touch tap on blank space clears an active highlight', () => {
    tap(document.getElementById('b')!);
    expect(anyOn()).toBe(true);
    tap(document.getElementById('blank')!);
    expect(anyOn()).toBe(false);
    expect(document.documentElement.hasAttribute('data-hl-active')).toBe(false);
  });

  it('(f) calling initHighlight twice still toggles exactly once per tap', () => {
    initHighlight();
    initHighlight();
    const a = document.getElementById('b')!;
    tap(a);
    expect(anyOn()).toBe(true);
    tap(a);
    expect(anyOn()).toBe(false);
  });

  it('(g) elements added while a key is active get data-hl-on; other keys do not', async () => {
    tap(document.getElementById('b')!);
    const added = document.createElement('div');
    added.setAttribute('data-hl', 'kv');
    const other = document.createElement('div');
    other.setAttribute('data-hl', 'other');
    document.body.append(added, other);
    await Promise.resolve();
    await new Promise((r) => setTimeout(r, 0));
    expect(added.hasAttribute('data-hl-on')).toBe(true);
    expect(other.hasAttribute('data-hl-on')).toBe(false);
  });

  it('(h) elements added with no active key stay untouched', async () => {
    const added = document.createElement('div');
    added.setAttribute('data-hl', 'kv');
    document.body.append(added);
    await new Promise((r) => setTimeout(r, 0));
    expect(added.hasAttribute('data-hl-on')).toBe(false);
  });

  it('(i) changing data-hl on an existing element re-syncs data-hl-on', async () => {
    const el = document.createElement('div');
    el.setAttribute('data-hl', 'kv');
    document.body.append(el);
    tap(document.getElementById('b')!);
    await new Promise((r) => setTimeout(r, 0));
    expect(el.hasAttribute('data-hl-on')).toBe(true);
    el.setAttribute('data-hl', 'other'); // 换成别的 key：不能再亮
    await new Promise((r) => setTimeout(r, 0));
    expect(el.hasAttribute('data-hl-on')).toBe(false);
    el.setAttribute('data-hl', 'kv'); // 换回当前高亮的 key：补上
    await new Promise((r) => setTimeout(r, 0));
    expect(el.hasAttribute('data-hl-on')).toBe(true);
    el.removeAttribute('data-hl');
    await new Promise((r) => setTimeout(r, 0));
    expect(el.hasAttribute('data-hl-on')).toBe(false);
  });
});
