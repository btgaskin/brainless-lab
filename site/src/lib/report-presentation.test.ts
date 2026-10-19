import { expect, test } from 'bun:test';
import { createHash } from 'node:crypto';
import { formatBytes, presentReport } from './report-presentation';
import type { PublishedReport } from './reports';

const png = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVQIHWP4z8DwHwAFgAI/ScLbtAAAAABJRU5ErkJggg==', 'base64');
function report(body_html: string): PublishedReport {
  return { id: 'study', revision: 2, article: { body_html } } as PublishedReport;
}

test('externalises exact figure bytes once, with dimensions and stable cache paths', () => {
  const tag = `<img loading="lazy" alt="Declared outcome" src="data:image/png;base64,${png.toString('base64')}">`;
  const source = report(`<h2>Results</h2>${tag}${tag}`);
  const before = source.article.body_html;
  const view = presentReport(source);
  expect(view.images).toHaveLength(1);
  expect(view.images[0].bytes.equals(png)).toBe(true);
  expect(view.images[0].href).toBe(`/report-figures/study/v2/${createHash('sha256').update(png).digest('hex')}.png`);
  expect(view.body_html).toContain('width="1" height="1"');
  expect(view.body_html).toContain('decoding="async"');
  expect(view.body_html).not.toContain('base64');
  expect(view.body_html).toContain('alt="Declared outcome"');
  expect(view.body_html).toContain('aria-label="Open Declared outcome at full size"');
  expect(source.article.body_html).toBe(before);
});

test('keeps existing section anchors and gives duplicate headings unique links', () => {
  const view = presentReport(report('<h2 id="report-section-1">Method</h2><h2>Results</h2><h2>Results</h2>'));
  expect(view.sections.map(section => section.href)).toEqual(['#report-section-1', '#report-results', '#report-results-2']);
  expect(view.body_html).toContain('id="report-results-2"');
});

test('rejects unrecognised image sources and uses readable download sizes', () => {
  expect(() => presentReport(report('<img src="https://example.com/image.png">'))).toThrow();
  expect(formatBytes(1024)).toBe('1.0 KiB');
  expect(formatBytes(2 * 1024 * 1024)).toBe('2.0 MiB');
});

test('shows the page title once and retains differently titled authored headings', () => {
  const source = report('<h1>Weights &amp; plasticity</h1><h2>Findings</h2>');
  source.article.title = 'Weights & plasticity';
  expect(presentReport(source).body_html).not.toContain('<h1>');
  source.article.title = 'Another title';
  expect(presentReport(source).body_html).toContain('<h1>Weights &amp; plasticity</h1>');
});

test('folds numerical tables while retaining exact values, captions and anchor identities', () => {
  const table = '<div class="table-wrap" tabindex="0"><table><tbody><tr><td>-0.123456789</td><td>source-hash</td></tr></tbody></table></div>';
  const caption = '<figcaption>Independent block means.</figcaption>';
  const source = report(`<figure id="view-results">${table}${caption}</figure>`);
  const before = source.article.body_html;
  const view = presentReport(source).body_html;
  expect(view).toContain('id="view-results"');
  expect(view).toContain('<summary>View full data table · 1 row</summary>');
  expect(view).toContain(table);
  expect(view).toContain(`</details>${caption}`);
  expect(source.article.body_html).toBe(before);
});
