import { afterEach, describe, expect, test } from 'bun:test';
import { createHash } from 'node:crypto';
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { downloadLabel, latestReports, readPublication, reportHref, storageLabel, type PublishedReport } from './reports';
import { matchesReport } from './report-filter';

const temporary: string[] = [];
afterEach(() => temporary.splice(0).forEach((directory) => rmSync(directory, { recursive: true, force: true })));

function fixture(body = '<p>A declared question and exploratory finding.</p>'): string {
  const directory = mkdtempSync(join(tmpdir(), 'brainlesslab-publication-'));
  temporary.push(directory);
  const article = { format: 'brainlesslab-article', format_version: 1, renderer_version: 1,
    id: 'small-study', title: 'Small study', description: 'A small exploratory study',
    authors: ['Bird'], tags: ['exploratory'], tasks: ['delayed_cue'], models: ['sorn'],
    operations: ['profile'], body_html: body };
  const assets: Record<string, string> = { 'article.json': JSON.stringify(article), 'index.html': '<html></html>', 'core.zip': 'inert archive fixture' };
  const artefacts: Record<string, { sha256: string; bytes: number }> = {};
  for (const [name, value] of Object.entries(assets)) {
    writeFileSync(join(directory, name), value);
    artefacts[name] = { sha256: createHash('sha256').update(value).digest('hex'), bytes: Buffer.byteLength(value) };
  }
  writeFileSync(join(directory, 'release.json'), JSON.stringify({ format: 'brainlesslab-publication',
    format_version: 1, renderer_version: 1, id: article.id, revision: 1, workspace: 'cue-study',
    capabilities: { report_readable: true }, artefacts }));
  return directory;
}

describe('publication display checks after trusted rendering', () => {
  test('has stable versioned links and exposes only public downloads', () => {
    const report = readPublication(fixture());
    expect(reportHref(report.id, report.revision)).toBe('/reports/small-study/v1/');
    expect(reportHref(report.id)).toBe('/reports/small-study/');
    expect(report.downloads.map((entry) => entry.name)).toEqual(['index.html', 'core.zip', 'release.json']);
    expect(report.downloads.every((entry) => entry.href.startsWith('/report-downloads/small-study/v1/'))).toBe(true);
    expect(() => reportHref('../escape', 1)).toThrow();
    expect(() => reportHref('safe', 0)).toThrow();
  });
  test('rejects changed bytes and unlisted files', () => {
    const changed = fixture();
    writeFileSync(join(changed, 'index.html'), 'changed');
    expect(() => readPublication(changed)).toThrow('artifact changed');
    const extra = fixture();
    writeFileSync(join(extra, 'unexpected.txt'), 'unlisted');
    expect(() => readPublication(extra)).toThrow('inventory mismatch');
  });
  test('publishes supplements whose immutable run identities include timestamps and underscores', () => {
    const directory = fixture();
    const name = 'run-data-delay_1-20261007T153000Z-abcdef01.zip';
    const bytes = Buffer.from('inert fixture');
    writeFileSync(join(directory, name), bytes);
    const release = JSON.parse(readFileSync(join(directory, 'release.json'), 'utf8'));
    release.artefacts[name] = { sha256: createHash('sha256').update(bytes).digest('hex'), bytes: bytes.length };
    writeFileSync(join(directory, 'release.json'), JSON.stringify(release));
    expect(readPublication(directory).downloads.some((entry) => entry.name === name)).toBe(true);
  });
  test('rejects active HTML even when its manifest hashes are consistent', () => {
    for (const body of ['<script>alert(1)</script>', '<img onerror="alert(1)" src="x">', '<a href="javascript:alert(1)">link</a>']) {
      expect(() => readPublication(fixture(body))).toThrow('active article HTML');
    }
  });
  test('selects the highest revision without discarding older routes', () => {
    const older = readPublication(fixture());
    const latest = { ...older, revision: 4 } as PublishedReport;
    expect(latestReports([latest, older])).toEqual([latest]);
    expect(reportHref(older.id, older.revision)).toBe('/reports/small-study/v1/');
  });
  test('reads format_version 2 publications with local assets, reconstitution, and external archives', () => {
    const directory = mkdtempSync(join(tmpdir(), 'brainlesslab-publication-v2-'));
    temporary.push(directory);
    mkdirSync(join(directory, 'assets'), { recursive: true });
    mkdirSync(join(directory, 'authoring'), { recursive: true });
    const png = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVQIHWP4z8DwHwAFgAI/ScLbtAAAAABJRU5ErkJggg==', 'base64');
    const article = {
      format: 'brainlesslab-article',
      format_version: 2,
      renderer_version: 3,
      id: 'baseline-study',
      title: 'Cross-model baselines',
      description: 'Baseline comparison across tasks.',
      authors: ['Ben Gaskin'],
      tags: ['flagship'],
      tasks: ['tracking', 'pong'],
      models: ['falandays', 'sorn'],
      operations: ['profile'],
      body_html: '<h2>Outcomes</h2><figure><img alt="Scores" src="assets/scores.png"></figure>',
    };
    const localFiles: Record<string, Buffer> = {
      'article.json': Buffer.from(JSON.stringify(article)),
      'assets/scores.png': png,
      'authoring/report.md': Buffer.from('# Cross-model baselines\n'),
      'spec-bundle.json': Buffer.from(JSON.stringify({ plans: [] })),
    };
    const artefacts: Record<string, { sha256: string; bytes: number }> = {};
    for (const [name, data] of Object.entries(localFiles)) {
      writeFileSync(join(directory, name), data);
      artefacts[name] = { sha256: createHash('sha256').update(data).digest('hex'), bytes: data.length };
    }
    const extHash = 'a'.repeat(64);
    writeFileSync(join(directory, 'release.json'), JSON.stringify({
      format: 'brainlesslab-publication',
      format_version: 2,
      renderer_version: 3,
      id: 'baseline-study',
      revision: 1,
      workspace: 'baselines',
      title: 'Cross-model baselines',
      summary: 'A short summary for the research index.',
      tier: 'flagship',
      display_order: 1,
      related_reports: [{ id: 'small-study', label: 'Small study', note: 'Earlier pilot.' }],
      further_work: 'Test longer horizons with matched seeds.',
      reconstitution: {
        git_revision: 'abc1234',
        package_version: '0.5.0',
        python_version: '3.12.13',
        command: 'uv run brainlesslab report reconstitute research/reports/baseline-study/v1',
      },
      capabilities: {
        report_readable: true,
        deterministic_reconstitution_specified: true,
        external_archives_pinned: true,
      },
      artefacts,
      external_artefacts: {
        'replication-data.zip': {
          bytes: 4096,
          sha256: extHash,
          url: 'https://github.com/btgaskin/brainless-lab/releases/download/v0.5.0/replication-data.zip',
          storage: 'github-release',
          description: 'Full trial tables and recordings.',
        },
      },
    }));

    const report = readPublication(directory);
    expect(report.formatVersion).toBe(2);
    expect(report.tier).toBe('flagship');
    expect(report.displayOrder).toBe(1);
    expect(report.summary).toBe('A short summary for the research index.');
    expect(report.relatedReports).toEqual([{ id: 'small-study', label: 'Small study', note: 'Earlier pilot.', revision: undefined }]);
    expect(report.furtherWork).toBe('Test longer horizons with matched seeds.');
    expect(report.reconstitution?.command).toContain('report reconstitute');
    expect(report.assets['assets/scores.png']?.bytes).toBe(png.length);
    expect(report.downloads.map((d) => d.name)).toEqual(['spec-bundle.json', 'release.json']);
    expect(report.externalArtefacts).toHaveLength(1);
    expect(storageLabel(report.externalArtefacts[0].storage)).toBe('GitHub Release');

    const background = { ...readPublication(fixture()), id: 'bg-study', tier: 'background' as const, displayOrder: 20 };
    expect(latestReports([background, report]).map((r) => r.id)).toEqual(['baseline-study', 'bg-study']);
  });
});

test('browse filters combine independent metadata fields and multiple search words', () => {
  const metadata = { workspace: ['cue-study'], authors: ['Bird'], tags: ['exploratory'],
    tasks: ['delayed_cue'], models: ['sorn'], operations: ['profile'], text: 'Small cue study exploratory finding' };
  expect(matchesReport(metadata, { tasks: 'delayed_cue', authors: 'Bird', q: 'CUE finding' })).toBe(true);
  expect(matchesReport(metadata, { models: 'falandays' })).toBe(false);
  expect(matchesReport(metadata, { q: 'missing finding' })).toBe(false);
});

test('download labels explain package purposes', () => {
  expect(downloadLabel('index.html')).toBe('Read offline (HTML)');
  expect(downloadLabel('core.zip')).toBe('Replication details (ZIP)');
  expect(downloadLabel('run-data-example.zip')).toBe('Original run data (ZIP)');
  expect(downloadLabel('analysis-data.zip')).toBe('Analysis inputs (ZIP)');
  expect(downloadLabel('release.json')).toBe('Package manifest (JSON)');
});

test('publication loader requires trusted regeneration before reading articles', async () => {
  const source = await Bun.file(new URL('./reports.ts', import.meta.url)).text();
  expect(source).toContain("'brainlesslab.publications', 'catalogue', REPORT_ROOT");
  expect(source.indexOf('const output = execFileSync')).toBeLessThan(source.indexOf('const report = readPublication(directory)'));
  const page = await Bun.file(new URL('../pages/reports/[id]/[revision].astro', import.meta.url)).text();
  expect(page).toContain('pagefind: isLatest');
  expect(page).toContain('set:html={presentation.body_html}');
  expect(page).not.toContain('client:');
  const browse = await Bun.file(new URL('../pages/reports/index.astro', import.meta.url)).text();
  expect(browse).toContain('content="0;url=/research/"');
  expect(browse).toContain('href="/research/"');
  const articles = await Bun.file(new URL('../components/ResearchArticles.astro', import.meta.url)).text();
  expect(articles).toContain('latestReports(loadPublications())');
  expect(articles).toContain('reportHref(report.id, report.revision)');
});
