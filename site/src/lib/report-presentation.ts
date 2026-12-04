import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { resolve, sep } from 'node:path';
import type { PublishedReport } from './reports';

export function formatBytes(bytes: number): string {
  return bytes < 1024 * 1024 ? `${(bytes / 1024).toFixed(1)} KiB` : `${(bytes / (1024 * 1024)).toFixed(1)} MiB`;
}

const SAFE_ASSET_REL = /^[A-Za-z0-9._-]+(?:\/[A-Za-z0-9._-]+)*\.(png|jpe?g|webp)$/i;

function pngDimensions(bytes: Buffer): string {
  if (
    bytes.length >= 24 &&
    bytes.subarray(0, 8).equals(Buffer.from([137, 80, 78, 71, 13, 10, 26, 10])) &&
    bytes.toString('ascii', 12, 16) === 'IHDR'
  ) {
    return ` width="${bytes.readUInt32BE(16)}" height="${bytes.readUInt32BE(20)}"`;
  }
  return '';
}

/** Presentation is derived from trusted, validated article bytes; exports remain immutable. */
export function presentReport(report: PublishedReport) {
  const images: { href: string; name: string; bytes: Buffer }[] = [];
  const sections: { href: string; html: string }[] = [];
  const used = new Set([...report.article.body_html.matchAll(/\bid="([^"]+)"/g)].map(m => m[1]));
  let body = report.article.body_html.replace(/<h2(?: id="([^"]+)")?>([\s\S]*?)<\/h2>/g, (_, existing: string | undefined, html: string) => {
    const slug = html.replace(/<[^>]*>/g, '').replace(/&[^;]+;/g, ' ').normalize('NFKD')
      .replace(/\p{M}/gu, '').toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '') || 'section';
    let id = existing ?? `report-${slug}`;
    if (!existing) for (let suffix = 2; used.has(id); suffix++) id = `report-${slug}-${suffix}`;
    used.add(id);
    sections.push({ href: `#${id}`, html });
    return `<h2 id="${id}">${html}</h2>`;
  });
  // Starlight supplies the page title. Preserve a different authored heading.
  const escapedTitle = report.article.title?.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;').replace(/'/g, '&#x27;');
  body = body.replace(/^(\s*)<h1>([\s\S]*?)<\/h1>/, (heading, space, title) => title === escapedTitle ? space : heading);
  body = body.replace(/<figure\b([^>]*)>([\s\S]*?)<\/figure>/g, (figure, attributes, contents: string) => {
    if (!contents.includes('<table>')) return figure;
    const caption = contents.match(/<figcaption>[\s\S]*?<\/figcaption>/)?.[0] ?? '';
    const table = contents.replace(caption, '');
    const rows = [...table.matchAll(/<tbody>([\s\S]*?)<\/tbody>/g)].reduce((count, match) => count + [...match[1].matchAll(/<tr>/g)].length, 0);
    return `<figure${attributes}><details class="report-data-table"><summary>View full data table${rows ? ` · ${rows} ${rows === 1 ? 'row' : 'rows'}` : ''}</summary>${table}</details>${caption}</figure>`;
  });
  body = body.replace(/<img\b[^>]*>/g, (tag) => {
    const dataMatch = tag.match(/src="data:image\/(png|jpeg|webp);base64,([A-Za-z0-9+/=]+)"/);
    const assetMatch = !dataMatch ? tag.match(/src="assets\/([^"]+)"/) : null;

    let srcMatch: string;
    let name: string;
    let bytes: Buffer;
    let isPng: boolean;

    if (dataMatch) {
      srcMatch = dataMatch[0];
      bytes = Buffer.from(dataMatch[2], 'base64');
      if (bytes.toString('base64') !== dataMatch[2]) throw new Error('invalid report figure encoding');
      isPng = dataMatch[1] === 'png';
      name = `${createHash('sha256').update(bytes).digest('hex')}.${dataMatch[1] === 'jpeg' ? 'jpg' : dataMatch[1]}`;
    } else if (assetMatch) {
      srcMatch = assetMatch[0];
      const relPath = assetMatch[1];
      const extMatch = relPath.match(SAFE_ASSET_REL);
      if (!extMatch || relPath.split('/').some((part) => !part || part === '.' || part === '..') || !report.directory) {
        throw new Error(`unsafe or unresolvable report asset: ${relPath}`);
      }
      const assetRoot = resolve(report.directory, 'assets');
      const fullPath = resolve(assetRoot, relPath);
      if (!fullPath.startsWith(assetRoot + sep)) {
        throw new Error(`report asset escapes publication directory: ${relPath}`);
      }
      bytes = readFileSync(fullPath);
      const manifestAsset = report.assets?.[`assets/${relPath}`];
      if (manifestAsset) {
        if (bytes.length !== manifestAsset.bytes || createHash('sha256').update(bytes).digest('hex') !== manifestAsset.sha256) {
          throw new Error(`report asset changed: assets/${relPath}`);
        }
      }
      isPng = extMatch[1].toLowerCase() === 'png';
      name = relPath;
    } else {
      throw new Error('report figures require embedded raster image bytes or validated local assets');
    }

    const href = `/report-figures/${report.id}/v${report.revision}/${name}`;
    if (!images.some(image => image.name === name)) images.push({ href, name, bytes });
    const declaredWidth = tag.match(/\bwidth="([1-9]\d*)"/);
    const declaredHeight = tag.match(/\bheight="([1-9]\d*)"/);
    let dimensions = declaredWidth && declaredHeight ? ` width="${declaredWidth[1]}" height="${declaredHeight[1]}"` : '';
    if (isPng) {
      const detected = pngDimensions(bytes);
      if (detected) dimensions = detected;
    }
    const image = tag.replace(srcMatch, `src="${href}"`).replace(/\s(?:loading|decoding|width|height)="[^"]*"/g, '')
      .replace(/>$/, ` loading="lazy" decoding="async"${dimensions}>`);
    const alt = tag.match(/\balt="([^"]*)"/)?.[1] || 'figure';
    return `<a class="report-figure-link" href="${href}" target="_blank" rel="noopener" aria-label="Open ${alt} at full size">${image}</a>`;
  });
  return { body_html: body, sections, images };
}
