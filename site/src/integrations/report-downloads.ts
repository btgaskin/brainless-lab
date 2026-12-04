import { createHash } from 'node:crypto';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import type { AstroIntegration } from 'astro';
import { loadPublications } from '../lib/reports';
import { presentReport } from '../lib/report-presentation';

function imageContentType(name: string): string {
  const lower = name.toLowerCase();
  if (lower.endsWith('.jpg') || lower.endsWith('.jpeg')) return 'image/jpeg';
  if (lower.endsWith('.webp')) return 'image/webp';
  return 'image/png';
}

/** Publish declared downloads after validation; authoring sources remain package data. */
export default function reportDownloads(): AstroIntegration {
  return { name: 'brainlesslab-report-downloads', hooks: {
    'astro:server:setup': ({ server }) => {
      server.middlewares.use(async (request, response, next) => {
        try {
          const pathname = new URL(request.url ?? '/', 'http://localhost').pathname;
          if (!pathname.startsWith('/report-downloads/') && !pathname.startsWith('/report-figures/')) return next();
          for (const report of loadPublications()) {
            const download = report.downloads.find(file => file.href === pathname);
            if (download) {
              const bytes = await readFile(join(report.directory, download.name));
              if (bytes.length !== download.bytes || createHash('sha256').update(bytes).digest('hex') !== download.sha256) throw new Error('publication download changed');
              response.setHeader('Content-Type', download.name.endsWith('.html') ? 'text/html; charset=utf-8' : download.name.endsWith('.json') ? 'application/json' : 'application/zip');
              response.end(bytes);
              return;
            }
            if (pathname.startsWith(`/report-figures/${report.id}/v${report.revision}/`)) {
              const image = presentReport(report).images.find(image => image.href === pathname);
              if (image) {
                response.setHeader('Content-Type', imageContentType(image.name));
                response.setHeader('Cache-Control', 'public, max-age=31536000, immutable');
                response.end(image.bytes);
                return;
              }
            }
          }
          next();
        } catch (error) { next(error); }
      });
    },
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
        const figures = join(fileURLToPath(dir), 'report-figures', report.id, `v${report.revision}`);
        await mkdir(figures, { recursive: true });
        for (const image of presentReport(report).images) {
          const target = join(figures, image.name);
          await mkdir(dirname(target), { recursive: true });
          await writeFile(target, image.bytes);
        }
      }
    },
  } };
}
