import { createHash } from 'node:crypto';
import type { PublishedReport } from './reports';

export function formatBytes(bytes: number): string {
  return bytes < 1024 * 1024 ? `${(bytes / 1024).toFixed(1)} KiB` : `${(bytes / (1024 * 1024)).toFixed(1)} MiB`;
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
    const match = tag.match(/src="data:image\/(png|jpeg|webp);base64,([A-Za-z0-9+/=]+)"/);
    if (!match) throw new Error('report figures require embedded raster image bytes');
    const bytes = Buffer.from(match[2], 'base64');
    if (bytes.toString('base64') !== match[2]) throw new Error('invalid report figure encoding');
    const name = `${createHash('sha256').update(bytes).digest('hex')}.${match[1] === 'jpeg' ? 'jpg' : match[1]}`;
    const href = `/report-figures/${report.id}/v${report.revision}/${name}`;
    if (!images.some(image => image.name === name)) images.push({ href, name, bytes });
    const declaredWidth = tag.match(/\bwidth="([1-9]\d*)"/);
    const declaredHeight = tag.match(/\bheight="([1-9]\d*)"/);
    let dimensions = declaredWidth && declaredHeight ? ` width="${declaredWidth[1]}" height="${declaredHeight[1]}"` : '';
    if (match[1] === 'png' && bytes.length >= 24 && bytes.subarray(0, 8).equals(Buffer.from([137, 80, 78, 71, 13, 10, 26, 10])) && bytes.toString('ascii', 12, 16) === 'IHDR') {
      dimensions = ` width="${bytes.readUInt32BE(16)}" height="${bytes.readUInt32BE(20)}"`;
    }
    const image = tag.replace(match[0], `src="${href}"`).replace(/\s(?:loading|decoding|width|height)="[^"]*"/g, '')
      .replace(/>$/, ` loading="lazy" decoding="async"${dimensions}>`);
    const alt = tag.match(/\balt="([^"]*)"/)?.[1] || 'figure';
    return `<a class="report-figure-link" href="${href}" target="_blank" rel="noopener" aria-label="Open ${alt} at full size">${image}</a>`;
  });
  return { body_html: body, sections, images };
}
