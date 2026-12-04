import { existsSync, readdirSync } from 'node:fs';
import { join } from 'node:path';

const REVISION_DIR = /^v([1-9]\d*)$/;
const REPORT_REVISION_PATH = /^\/reports\/([a-z0-9-]+)\/v([1-9]\d*)\/?$/;
const REPORT_INDEX_PATH = /^\/reports(?:\/[a-z0-9-]+)?\/?$/;

export function discoverLatestReportRevisions(reportRoot: string): Map<string, number> {
  const latest = new Map<string, number>();
  if (!existsSync(reportRoot)) return latest;
  for (const idEntry of readdirSync(reportRoot, { withFileTypes: true })) {
    if (!idEntry.isDirectory()) continue;
    const idDir = join(reportRoot, idEntry.name);
    let maxRevision = 0;
    for (const revEntry of readdirSync(idDir, { withFileTypes: true })) {
      if (!revEntry.isDirectory()) continue;
      const match = revEntry.name.match(REVISION_DIR);
      if (!match) continue;
      if (!existsSync(join(idDir, revEntry.name, 'release.json'))) continue;
      const rev = Number(match[1]);
      if (rev > maxRevision) maxRevision = rev;
    }
    if (maxRevision > 0) latest.set(idEntry.name, maxRevision);
  }
  return latest;
}

export function createSitemapFilter(options: {
  redirectSources: string[];
  reportRoot: string;
}): (page: string) => boolean {
  const excludedPaths = new Set<string>(['/404', '/404/']);
  for (const source of options.redirectSources) {
    const normalised = source.startsWith('/') ? source : `/${source}`;
    excludedPaths.add(normalised);
    excludedPaths.add(normalised.endsWith('/') ? normalised.slice(0, -1) : `${normalised}/`);
  }

  let latestCache: Map<string, number> | undefined;

  return (page: string): boolean => {
    let pathname: string;
    try {
      pathname = new URL(page).pathname;
    } catch {
      pathname = page.startsWith('/') ? page : `/${page}`;
    }

    if (excludedPaths.has(pathname)) return false;
    if (REPORT_INDEX_PATH.test(pathname)) return false;

    const reportMatch = pathname.match(REPORT_REVISION_PATH);
    if (reportMatch) {
      if (!latestCache) {
        latestCache = discoverLatestReportRevisions(options.reportRoot);
      }
      const [, id, revisionText] = reportMatch;
      const latestRevision = latestCache.get(id);
      if (latestRevision !== undefined && Number(revisionText) !== latestRevision) {
        return false;
      }
    }

    return true;
  };
}
