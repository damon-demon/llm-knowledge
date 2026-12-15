import { describe, expect, it } from 'vitest';
import { nextHighlight } from '../../src/lib/highlight';

describe('nextHighlight', () => {
  it('follows the mouse: enter sets the key, leave clears only that key', () => {
    expect(nextHighlight(null, { type: 'enter', key: 'kv' })).toBe('kv');
    expect(nextHighlight('kv', { type: 'enter', key: 'q' })).toBe('q');
    expect(nextHighlight('kv', { type: 'leave', key: 'kv' })).toBeNull();
    expect(nextHighlight('q', { type: 'leave', key: 'kv' })).toBe('q');
  });
  it('toggles on tap', () => {
    expect(nextHighlight(null, { type: 'tap', key: 'kv' })).toBe('kv');
    expect(nextHighlight('kv', { type: 'tap', key: 'kv' })).toBeNull();
    expect(nextHighlight('q', { type: 'tap', key: 'kv' })).toBe('kv');
  });
  it('clears', () => {
    expect(nextHighlight('kv', { type: 'clear' })).toBeNull();
  });
});
