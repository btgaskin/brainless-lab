import { createHash } from 'node:crypto';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import type { AstroIntegration } from 'astro';
import { loadPublications } from '../lib/reports';

/** Publish declared downloads after validation; authoring sources remain package data. */
export default function reportDownloads(): AstroIntegration {
  return { name: 'brainlesslab-report-downloads', hooks: {
    'astro:build:setup': () => { loadPublications(); },
    'astro:build:done': async ({ dir }) => {
      for (const report of loadPublications()) {
        const destination = join(fileURLToPath(dir), 'report-downloads', report.id, `v${report.revision}`);
        await mkdir(destination, { recursive: true });
        for (const download of report.downloads) {
          const bytes = await readFile(join(report.directory, download.name));
          if (bytes.length !== download.bytes || createHash('sha256').update(bytes).digest('hex') !== download.sha256) {
            throw new Error('publication download changed during the site build');
          }
          await writeFile(join(destination, download.name), bytes);
        }
      }
    },
  } };
}
