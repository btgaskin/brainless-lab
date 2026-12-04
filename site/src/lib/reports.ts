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
const SHA256 = /^[a-f0-9]{64}$/i;

export type ReportTier = 'flagship' | 'background';

export interface RelatedReport {
  id: string;
  label: string;
  note?: string;
  revision?: number;
}

export interface ReportReconstitution {
  git_revision?: string;
  package_version?: string;
  uv_lock_sha256?: string;
  python_version?: string;
  command?: string;
  plans?: unknown[];
  analyses?: unknown[];
}

export interface ExternalArtefact {
  name: string;
  bytes: number;
  sha256: string;
  url: string;
  storage?: string;
  description?: string;
  contents?: string[];
}

export interface ReportAsset {
  name: string;
  bytes: number;
  sha256: string;
}

export interface ReportArticle {
  format: 'brainlesslab-article';
  format_version: 1 | 2;
  renderer_version: 1 | 2 | 3;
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
  formatVersion: 1 | 2;
  workspace: string;
  directory: string;
  summary: string;
  tier: ReportTier;
  displayOrder: number;
  relatedReports: RelatedReport[];
  furtherWork?: string;
  reconstitution?: ReportReconstitution;
  article: ReportArticle;
  capabilities: Record<string, boolean>;
  downloads: { name: string; bytes: number; sha256: string; href: string }[];
  externalArtefacts: ExternalArtefact[];
  assets: Record<string, ReportAsset>;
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
  if (name === 'spec-bundle.json') return 'Specification bundle (JSON)';
  if (name === 'release.json') return 'Package manifest (JSON)';
  return name;
}

export function storageLabel(storage?: string): string {
  if (storage === 'github-release') return 'GitHub Release';
  if (storage === 'r2') return 'Cloudflare R2';
  if (storage === 'zenodo') return 'Zenodo';
  return storage || 'External archive';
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

function parseRelatedReports(raw: unknown): RelatedReport[] {
  if (raw === undefined || raw === null) return [];
  if (!Array.isArray(raw)) throw new Error('invalid related_reports metadata');
  return raw.map((item) => {
    if (!item || typeof item !== 'object') throw new Error('invalid related report entry');
    const record = item as Record<string, unknown>;
    if (typeof record.id !== 'string' || !ID.test(record.id)) {
      throw new Error('invalid related report id');
    }
    const label = typeof record.label === 'string' && record.label.trim()
      ? record.label
      : typeof record.title === 'string' && record.title.trim()
        ? record.title
        : record.id;
    const note = typeof record.note === 'string' ? record.note : undefined;
    let revision: number | undefined;
    if (record.revision !== undefined) {
      if (!Number.isInteger(record.revision) || (record.revision as number) < 1) {
        throw new Error('invalid related report revision');
      }
      revision = record.revision as number;
    }
    return { id: record.id, label, note, revision };
  });
}

function parseExternalArtefacts(raw: unknown): ExternalArtefact[] {
  if (raw === undefined || raw === null) return [];
  if (typeof raw !== 'object' || Array.isArray(raw)) throw new Error('invalid external_artefacts metadata');
  const entries: ExternalArtefact[] = [];
  for (const [name, value] of Object.entries(raw as Record<string, unknown>)) {
    if (!/^[A-Za-z0-9][A-Za-z0-9._-]*$/.test(name) || !value || typeof value !== 'object') {
      throw new Error('invalid external artefact entry');
    }
    const record = value as Record<string, unknown>;
    if (
      typeof record.url !== 'string' ||
      !record.url.startsWith('https://') ||
      !Number.isInteger(record.bytes) ||
      (record.bytes as number) < 0 ||
      typeof record.sha256 !== 'string' ||
      !SHA256.test(record.sha256)
    ) {
      throw new Error('invalid external artefact descriptor');
    }
    entries.push({
      name,
      bytes: record.bytes as number,
      sha256: record.sha256.toLowerCase(),
      url: record.url,
      storage: typeof record.storage === 'string' ? record.storage : undefined,
      description: typeof record.description === 'string' ? record.description : undefined,
      contents: Array.isArray(record.contents) && record.contents.every((c) => typeof c === 'string')
        ? (record.contents as string[])
        : undefined,
    });
  }
  return entries.sort((a, b) => a.name.localeCompare(b.name));
}

function parseReconstitution(raw: unknown): ReportReconstitution | undefined {
  if (raw === undefined || raw === null) return undefined;
  if (typeof raw !== 'object' || Array.isArray(raw)) throw new Error('invalid reconstitution metadata');
  const record = raw as Record<string, unknown>;
  const out: ReportReconstitution = {};
  for (const key of ['git_revision', 'package_version', 'uv_lock_sha256', 'python_version', 'command'] as const) {
    if (record[key] !== undefined) {
      if (typeof record[key] !== 'string') throw new Error(`invalid reconstitution.${key}`);
      out[key] = record[key] as string;
    }
  }
  if (record.plans !== undefined) {
    if (!Array.isArray(record.plans)) throw new Error('invalid reconstitution.plans');
    out.plans = record.plans;
  }
  if (record.analyses !== undefined) {
    if (!Array.isArray(record.analyses)) throw new Error('invalid reconstitution.analyses');
    out.analyses = record.analyses;
  }
  return out;
}

/** Additional byte checks after the trusted Python renderer has regenerated the article. */
export function readPublication(directory: string): PublishedReport {
  const paths = files(directory);
  if (paths.reduce((size, path) => size + lstatSync(path).size, 0) > LIMIT) {
    throw new Error('publication exceeds 25 MiB');
  }
  const release = JSON.parse(readFileSync(join(directory, 'release.json'), 'utf8'));
  const validV1 = release.format_version === 1 && [1, 2].includes(release.renderer_version);
  const validV2 = release.format_version === 2 && release.renderer_version === 3;
  if (
    release.format !== 'brainlesslab-publication' ||
    (!validV1 && !validV2) ||
    !ID.test(release.id) ||
    !Number.isInteger(release.revision) ||
    release.revision < 1
  ) {
    throw new Error('unsupported publication identity or format');
  }
  const actual = paths.map((path) => relative(directory, path).split(sep).join('/')).sort();
  const expected = [...Object.keys(release.artefacts), 'release.json'].sort();
  if (JSON.stringify(actual) !== JSON.stringify(expected)) throw new Error('publication inventory mismatch');
  const downloads: PublishedReport['downloads'] = [];
  const assets: Record<string, ReportAsset> = {};
  for (const [name, entry] of Object.entries(release.artefacts) as [string, { sha256: string; bytes: number }][]) {
    const path = contained(directory, name);
    const data = readFileSync(path);
    if (createHash('sha256').update(data).digest('hex') !== entry.sha256 || data.length !== entry.bytes) {
      throw new Error('publication artifact changed');
    }
    if (name.startsWith('assets/')) {
      assets[name] = { name, ...entry };
    }
    // Source and article JSON are reviewed package inputs, never public asset routes.
    if (name === 'index.html' || name === 'spec-bundle.json' || (/^[A-Za-z0-9][A-Za-z0-9._-]*\.zip$/.test(name))) {
      downloads.push({ name, ...entry, href: `/report-downloads/${release.id}/v${release.revision}/${name}` });
    }
  }
  const article = JSON.parse(readFileSync(join(directory, 'article.json'), 'utf8')) as ReportArticle;
  if (
    article.format !== 'brainlesslab-article' ||
    ![1, 2].includes(article.format_version) ||
    article.renderer_version !== release.renderer_version ||
    article.id !== release.id ||
    typeof article.body_html !== 'string'
  ) {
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
  const tier: ReportTier = release.tier === undefined
    ? 'flagship'
    : release.tier === 'flagship' || release.tier === 'background'
      ? release.tier
      : (() => { throw new Error('invalid report tier'); })();
  const displayOrder = release.display_order === undefined
    ? 100
    : Number.isInteger(release.display_order)
      ? (release.display_order as number)
      : (() => { throw new Error('invalid report display_order'); })();
  const summary = typeof release.summary === 'string' && release.summary.trim()
    ? release.summary
    : article.description;
  if (release.further_work !== undefined && typeof release.further_work !== 'string') {
    throw new Error('invalid report further_work');
  }
  const relatedReports = parseRelatedReports(release.related_reports);
  const externalArtefacts = parseExternalArtefacts(release.external_artefacts);
  const reconstitution = parseReconstitution(release.reconstitution);

  const releaseBytes = readFileSync(join(directory, 'release.json'));
  downloads.push({
    name: 'release.json',
    bytes: releaseBytes.length,
    sha256: createHash('sha256').update(releaseBytes).digest('hex'),
    href: `/report-downloads/${release.id}/v${release.revision}/release.json`,
  });
  return {
    id: release.id,
    revision: release.revision,
    formatVersion: release.format_version,
    workspace: release.workspace,
    directory,
    summary,
    tier,
    displayOrder,
    relatedReports,
    furtherWork: release.further_work,
    reconstitution,
    article,
    capabilities: release.capabilities ?? {},
    downloads,
    externalArtefacts,
    assets,
  };
}

let catalogue: PublishedReport[] | undefined;

export function loadPublications(): PublishedReport[] {
  if (catalogue) return catalogue;
  const venvPython = repository
    ? join(repository, process.platform === 'win32' ? '.venv/Scripts/python.exe' : '.venv/bin/python')
    : '';
  const hasVenv = Boolean(venvPython && existsSync(venvPython));
  const command = hasVenv ? venvPython : 'uv';
  const args = hasVenv
    ? ['-m', 'brainlesslab.publications', 'catalogue', REPORT_ROOT]
    : ['run', '--locked', '--extra', 'reports', 'python', '-m', 'brainlesslab.publications', 'catalogue', REPORT_ROOT];
  const output = execFileSync(command, args, {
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
  return [...latest.values()].sort(
    (a, b) => (a.displayOrder ?? 100) - (b.displayOrder ?? 100) || a.article.title.localeCompare(b.article.title),
  );
}
