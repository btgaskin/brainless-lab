export const filterKeys = ['workspace', 'authors', 'tags', 'tasks', 'models', 'operations'] as const;
export type ReportFilters = Partial<Record<(typeof filterKeys)[number], string>> & { q?: string };
export type FilterMetadata = Record<(typeof filterKeys)[number], string[]> & { text: string };

export function matchesReport(metadata: FilterMetadata, filters: ReportFilters): boolean {
  const words = (filters.q ?? '').trim().toLocaleLowerCase().split(/\s+/).filter(Boolean);
  return words.every((word) => metadata.text.toLocaleLowerCase().includes(word)) &&
    filterKeys.every((key) => !filters[key] || metadata[key].includes(filters[key]!));
}
