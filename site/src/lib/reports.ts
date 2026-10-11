import { createHash } from 'node:crypto';
import { execFileSync } from 'node:child_process';
import { existsSync, lstatSync, readFileSync, readdirSync } from 'node:fs';
import { join, relative, resolve, sep } from 'node:path';

const repository = [process.cwd(), resolve(process.cwd(), '..')].find((candidate) =>
  existsSync(join(candidate, 'pyproject.toml')) && existsSync(join(candidate, 'site/astro.config.mjs')),
);
if (!repository) throw new Error('cannot locate the BrainlessLab repository for report validation');
export const REPORT_ROOT = join(repository, 'research/reports');
const LIMIT = 25 * 1024 * 1024;
const ID = /^[a-z0-9]+(?:-[a-z0-9]+)*$/;

export interface ReportArticle {
  format: 'brainlesslab-article';
  format_version: 1;
  renderer_version: 1 | 2;
  id: string;
  title: string;
  description: string;
  authors: string[];
  tags: string[];
  tasks: string[];
  models: string[];
  operations: string[];
  analysis_count?: number;
  body_html: string;
}

export interface PublishedReport {
  id: string;
  revision: number;
  workspace: string;
  directory: string;
  article: ReportArticle;
  capabilities: Record<string, boolean>;
  downloads: { name: string; bytes: number; sha256: string; href: string }[];
}

export function reportHref(id: string, revision?: number): string {
  if (!ID.test(id) || (revision !== undefined && (!Number.isInteger(revision) || revision < 1))) {
    throw new Error('invalid report route identity');
  }
  return `/reports/${id}/${revision === undefined ? '' : `v${revision}/`}`;
}

export function downloadLabel(name: string): string {
  if (name === 'index.html') return 'Read offline (HTML)';
  if (name === 'core.zip') return 'Replication details (ZIP)';
  if (name.startsWith('run-data-')) return 'Original run data (ZIP)';
  if (name === 'analysis-data.zip') return 'Analysis inputs (ZIP)';
  if (name === 'release.json') return 'Package manifest (JSON)';
  return name;
}

function files(directory: string): string[] {
  return readdirSync(directory).flatMap((name) => {
    const path = join(directory, name);
    const stat = lstatSync(path);
    if (stat.isSymbolicLink()) throw new Error('publication files cannot be symlinks');
    if (stat.isDirectory()) return files(path);
    if (!stat.isFile()) throw new Error('publication files must be regular files');
    return [path];
  });
}

function contained(directory: string, name: string): string {
  if (!name || name.includes('\\') || name.includes(':') || name.split('/').some((p) => !p || p === '.' || p === '..')) {
    throw new Error('unsafe publication path');
  }
  const path = resolve(directory, name);
  if (!path.startsWith(resolve(directory) + sep)) throw new Error('unsafe publication path');
  return path;
}

/** Additional byte checks after the trusted Python renderer has regenerated the article. */
export function readPublication(directory: string): PublishedReport {
  const paths = files(directory);
  if (paths.reduce((size, path) => size + lstatSync(path).size, 0) > LIMIT) {
    throw new Error('publication exceeds 25 MiB');
  }
  const release = JSON.parse(readFileSync(join(directory, 'release.json'), 'utf8'));
  if (release.format !== 'brainlesslab-publication' || release.format_version !== 1 || ![1, 2].includes(release.renderer_version) || !ID.test(release.id) || !Number.isInteger(release.revision) || release.revision < 1) {
    throw new Error('unsupported publication identity or format');
  }
  const actual = paths.map((path) => relative(directory, path).split(sep).join('/')).sort();
  const expected = [...Object.keys(release.artefacts), 'release.json'].sort();
  if (JSON.stringify(actual) !== JSON.stringify(expected)) throw new Error('publication inventory mismatch');
  const downloads: PublishedReport['downloads'] = [];
  for (const [name, entry] of Object.entries(release.artefacts) as [string, { sha256: string; bytes: number }][]) {
    const path = contained(directory, name);
    const data = readFileSync(path);
    if (createHash('sha256').update(data).digest('hex') !== entry.sha256 || data.length !== entry.bytes) {
      throw new Error('publication artifact changed');
    }
    // Source and article JSON are reviewed package inputs, never public asset routes.
    if (name === 'index.html' || (/^[A-Za-z0-9][A-Za-z0-9._-]*\.zip$/.test(name))) {
      downloads.push({ name, ...entry, href: `/report-downloads/${release.id}/v${release.revision}/${name}` });
    }
  }
  const article = JSON.parse(readFileSync(join(directory, 'article.json'), 'utf8')) as ReportArticle;
  if (article.format !== 'brainlesslab-article' || article.format_version !== 1 || article.renderer_version !== release.renderer_version || article.id !== release.id || typeof article.body_html !== 'string') {
    throw new Error('unsupported report article');
  }
  for (const key of ['authors', 'tags', 'tasks', 'models', 'operations'] as const) {
    if (!Array.isArray(article[key]) || article[key].some((value) => typeof value !== 'string')) {
      throw new Error('invalid report metadata');
    }
  }
  if (typeof article.title !== 'string' || typeof article.description !== 'string' || typeof release.workspace !== 'string') {
    throw new Error('invalid report metadata');
  }
  // Defence in depth. Author HTML is disabled by the trusted renderer; its article
  // comparison is the acceptance boundary, rather than this small active-HTML check.
  if (/<\s*(?:script|iframe|object|embed|form|style|link|meta|base)\b/i.test(article.body_html) || /\s(?:on[a-z]+|srcdoc)\s*=/i.test(article.body_html) || /(?:javascript|vbscript)\s*:/i.test(article.body_html)) {
    throw new Error('active article HTML is unsupported');
  }
  const releaseBytes = readFileSync(join(directory, 'release.json'));
  downloads.push({ name: 'release.json', bytes: releaseBytes.length,
    sha256: createHash('sha256').update(releaseBytes).digest('hex'),
    href: `/report-downloads/${release.id}/v${release.revision}/release.json` });
  return { id: release.id, revision: release.revision, workspace: release.workspace,
    directory, article, capabilities: release.capabilities, downloads };
}

let catalogue: PublishedReport[] | undefined;

export function loadPublications(): PublishedReport[] {
  if (catalogue) return catalogue;
  const output = execFileSync('uv', ['run', '--locked', '--extra', 'reports', 'python', '-m',
    'brainlesslab.publications', 'catalogue', REPORT_ROOT], {
    cwd: repository, encoding: 'utf8', maxBuffer: 16 * 1024 * 1024,
  });
  const validated = JSON.parse(output);
  if (!Array.isArray(validated.reports)) throw new Error('invalid trusted publication catalogue');
  catalogue = validated.reports.map((entry: { id: string; revision: number }) => {
    reportHref(entry.id, entry.revision);
    const directory = join(REPORT_ROOT, entry.id, `v${entry.revision}`);
    if (!existsSync(directory)) throw new Error('validated report directory is missing');
    const report = readPublication(directory);
    if (report.id !== entry.id || report.revision !== entry.revision) throw new Error('report path does not match identity');
    return report;
  });
  return catalogue!;
}

export function latestReports(reports: PublishedReport[]): PublishedReport[] {
  const latest = new Map<string, PublishedReport>();
  for (const report of reports) {
    if (!latest.has(report.id) || latest.get(report.id)!.revision < report.revision) latest.set(report.id, report);
  }
  return [...latest.values()].sort((a, b) => a.article.title.localeCompare(b.article.title));
}
