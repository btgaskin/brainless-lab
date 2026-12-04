import { afterEach, describe, expect, test } from 'bun:test';
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createSitemapFilter } from './sitemap-filter';

const temporary: string[] = [];
afterEach(() => temporary.splice(0).forEach((dir) => rmSync(dir, { recursive: true, force: true })));

describe('sitemap filter', () => {
  test('excludes 404, redirects, report redirect stubs, and superseded revisions while keeping latest reports and docs', () => {
    const root = mkdtempSync(join(tmpdir(), 'brainlesslab-sitemap-'));
    temporary.push(root);
    for (const rel of ['study-a/v1', 'study-a/v3', 'study-b/v2']) {
      mkdirSync(join(root, rel), { recursive: true });
      writeFileSync(join(root, rel, 'release.json'), '{}');
    }

    const filter = createSitemapFilter({
      redirectSources: ['/core/getting-started', '/analysis'],
      reportRoot: root,
    });

    expect(filter('https://brainless-lab.com/')).toBe(true);
    expect(filter('https://brainless-lab.com/research/')).toBe(true);
    expect(filter('https://brainless-lab.com/reports/study-a/v3/')).toBe(true);
    expect(filter('https://brainless-lab.com/reports/study-b/v2/')).toBe(true);

    expect(filter('https://brainless-lab.com/404/')).toBe(false);
    expect(filter('https://brainless-lab.com/core/getting-started/')).toBe(false);
    expect(filter('https://brainless-lab.com/analysis/')).toBe(false);
    expect(filter('https://brainless-lab.com/reports/')).toBe(false);
    expect(filter('https://brainless-lab.com/reports/study-a/')).toBe(false);
    expect(filter('https://brainless-lab.com/reports/study-a/v1/')).toBe(false);
  });
});
