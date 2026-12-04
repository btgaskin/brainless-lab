import { getCollection } from 'astro:content';
import type { APIRoute } from 'astro';
import { OGImageRoute } from 'astro-og-canvas';
import { homepageImage } from '../../og/homepage';
import { loadPublications } from '../../lib/reports';

const entries = await getCollection(
  'docs',
  ({ id, data }) => id !== '404' && (import.meta.env.MODE !== 'production' || data.draft === false),
);

interface OgPageMeta {
  title: string;
  description?: string;
}

const reportEntries: [string, OgPageMeta][] = loadPublications().map((report) => [
  `reports/${report.id}/v${report.revision}`,
  {
    title: report.article.title,
    description: report.summary || report.article.description,
  },
]);

const pages: Record<string, OgPageMeta> = Object.fromEntries([
  ...entries.map(({ id, data }): [string, OgPageMeta] => [
    id || 'index',
    { title: data.title, description: data.description },
  ]),
  ...reportEntries,
]);

const truncate = (value: string | undefined, maxLength = 160) => {
  const characters = Array.from(value ?? '');
  if (characters.length <= maxLength) return value;
  return `${characters.slice(0, maxLength - 1).join('').trimEnd()}…`;
};

const route = await OGImageRoute({
  pages,
  // The route filename supplies `.png`; keep the dynamic parameter extension-free.
  getSlug: (path) => path,
  getImageOptions: (_path, page) => ({
    title: page.title,
    description: truncate(page.description),
    logo: {
      path: './src/assets/brainless-lab-icon.png',
      size: [96],
    },
    bgGradient: [
      [47, 111, 94],
      [32, 31, 28],
    ],
    border: {
      color: [125, 196, 172],
      width: 10,
      side: 'inline-start',
    },
    padding: 64,
    // Keep documentation builds deterministic and usable offline. KaTeX is an
    // existing site dependency, so its bundled sans font is available after
    // the ordinary frozen install without a build-time network request.
    fonts: ['./node_modules/katex/dist/fonts/KaTeX_SansSerif-Regular.ttf'],
    font: {
      title: {
        color: [246, 243, 234],
        size: 68,
        lineHeight: 1.05,
        families: ['KaTeX_SansSerif'],
      },
      description: {
        color: [236, 232, 223],
        size: 34,
        lineHeight: 1.25,
        families: ['KaTeX_SansSerif'],
      },
    },
  }),
});

export const getStaticPaths = route.getStaticPaths;
export const GET: APIRoute = async (context) => {
  if (context.params.routes !== 'index') return route.GET(context);
  return new Response(await homepageImage(), { headers: { 'Content-Type': 'image/png' } });
};
