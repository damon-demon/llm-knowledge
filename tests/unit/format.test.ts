import { describe, expect, it } from 'vitest';
import { formatBytes, formatMonth } from '../../src/lib/format';

describe('formatMonth', () => {
  it('formats a YAML date as YYYY-MM', () => {
    expect(formatMonth(new Date('2026-12-14T00:00:00Z'))).toBe('2026-12');
    expect(formatMonth(new Date('2027-03-01T00:00:00Z'))).toBe('2027-03');
  });
});

describe('formatBytes', () => {
  it('uses binary units with at most one decimal', () => {
    expect(formatBytes(512)).toBe('512 B');
    expect(formatBytes(2 ** 29)).toBe('512 MiB');
    expect(formatBytes(2 ** 31)).toBe('2 GiB');
    expect(formatBytes(1.5 * 2 ** 30)).toBe('1.5 GiB');
    expect(formatBytes(2 ** 36)).toBe('64 GiB');
    expect(formatBytes(2 ** 50)).toBe('1024 TiB');
  });
  it('carries over to the next unit instead of printing 1024.0', () => {
    expect(formatBytes(0)).toBe('0 B');
    expect(formatBytes(1023)).toBe('1023 B');
    expect(formatBytes(1024)).toBe('1 KiB');
    expect(formatBytes(1025)).toBe('1 KiB');
    expect(formatBytes(1048575)).toBe('1 MiB');
  });
});
