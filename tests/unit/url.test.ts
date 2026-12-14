import { describe, expect, it } from 'vitest';
import { joinBase } from '../../src/lib/url';

describe('joinBase', () => {
  it('returns the base itself for an empty path', () => {
    expect(joinBase('/')).toBe('/');
    expect(joinBase('/repo/')).toBe('/repo/');
  });
  it('adds a trailing slash to the base when missing', () => {
    expect(joinBase('/repo', 'quiz/')).toBe('/repo/quiz/');
  });
  it('strips leading slashes from the path', () => {
    expect(joinBase('/repo/', '/quiz/')).toBe('/repo/quiz/');
    expect(joinBase('/', '//transformer/gqa/')).toBe('/transformer/gqa/');
  });
});
