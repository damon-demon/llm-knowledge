import { describe, expect, it } from 'vitest';
import { formatMonth } from '../../src/lib/format';

describe('formatMonth', () => {
  it('formats a YAML date as YYYY-MM', () => {
    expect(formatMonth(new Date('2026-12-14T00:00:00Z'))).toBe('2026-12');
    expect(formatMonth(new Date('2027-03-01T00:00:00Z'))).toBe('2027-03');
  });
});
