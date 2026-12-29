import { useEffect, useMemo, useState } from "react";

import { catalogRecords } from "./catalog-data";

type CatalogKind = "model" | "data";
type CatalogEntry = {
  kind: CatalogKind;
  group: string;
  title: string;
  summary: string;
  url: string;
  chips: readonly string[];
  filters: Readonly<Record<string, readonly string[]>>;
};
type SelectedFilters = Record<string, string[]>;

const records = catalogRecords as readonly CatalogEntry[];
const pageSize = 12;
const filterOrder: Record<CatalogKind, string[]> = {
  model: ["class", "provider", "backend", "product", "region", "gpu", "year"],
  data: [
    "data class",
    "dataset family",
    "provider",
    "product",
    "region",
    "gpu",
    "year",
  ],
};

function parameterName(group: string) {
  return group.replaceAll(" ", "_");
}

function titleCase(value: string) {
  return value.replace(/\b\w/g, (letter) => letter.toUpperCase());
}

function initialState() {
  if (typeof window === "undefined") {
    return {
      kind: "model" as CatalogKind,
      query: "",
      page: 1,
      filters: {} as SelectedFilters,
    };
  }
  const params = new URLSearchParams(window.location.search);
  const requested = (params.get("tab") || params.get("catalog") || "models").toLowerCase();
  const kind: CatalogKind = ["data", "datasource", "datasources", "data-sources"].includes(
    requested,
  )
    ? "data"
    : "model";
  const filters: SelectedFilters = {};
  for (const group of filterOrder[kind]) {
    const values = params.getAll(parameterName(group));
    if (values.length) filters[group] = values;
  }
  return {
    kind,
    query: params.get("q") || "",
    page: Math.max(1, Number.parseInt(params.get("page") || "1", 10) || 1),
    filters,
  };
}

export function Catalog() {
  const [kind, setKind] = useState<CatalogKind>("model");
  const [query, setQuery] = useState("");
  const [page, setPage] = useState(1);
  const [filters, setFilters] = useState<SelectedFilters>({});
  const [hydrated, setHydrated] = useState(false);

  const kindRecords = useMemo(
    () => records.filter((record) => record.kind === kind),
    [kind],
  );
  const options = useMemo(() => {
    const output: Record<string, { value: string; count: number }[]> = {};
    for (const group of filterOrder[kind]) {
      const counts = new Map<string, number>();
      for (const record of kindRecords) {
        for (const value of record.filters[group] || []) {
          counts.set(value, (counts.get(value) || 0) + 1);
        }
      }
      output[group] = [...counts]
        .map(([value, count]) => ({ value, count }))
        .sort((a, b) => b.count - a.count || a.value.localeCompare(b.value));
    }
    return output;
  }, [kind, kindRecords]);
  const filtered = useMemo(() => {
    const normalizedQuery = query.trim().toLowerCase();
    return kindRecords.filter((record) => {
      const searchText = [
        record.title,
        record.summary,
        record.group,
        ...record.chips,
      ]
        .join(" ")
        .toLowerCase();
      if (normalizedQuery && !searchText.includes(normalizedQuery)) return false;
      return Object.entries(filters).every(([group, selected]) => {
        if (!selected.length) return true;
        const values = record.filters[group] || [];
        return selected.some((value) => values.includes(value));
      });
    });
  }, [filters, kindRecords, query]);

  const pageCount = Math.max(1, Math.ceil(filtered.length / pageSize));
  const currentPage = Math.min(page, pageCount);
  const start = (currentPage - 1) * pageSize;
  const visible = filtered.slice(start, start + pageSize);

  useEffect(() => {
    const state = initialState();
    setKind(state.kind);
    setQuery(state.query);
    setPage(state.page);
    setFilters(state.filters);
    setHydrated(true);
  }, []);

  useEffect(() => {
    if (!hydrated || typeof window === "undefined") return;
    const params = new URLSearchParams();
    params.set("tab", kind === "data" ? "data" : "models");
    if (query.trim()) params.set("q", query.trim());
    if (currentPage > 1) params.set("page", String(currentPage));
    for (const [group, values] of Object.entries(filters)) {
      for (const value of [...values].sort()) {
        params.append(parameterName(group), value);
      }
    }
    window.history.replaceState(
      null,
      "",
      `${window.location.pathname}?${params.toString()}${window.location.hash}`,
    );
  }, [currentPage, filters, hydrated, kind, query]);

  function changeKind(nextKind: CatalogKind) {
    setKind(nextKind);
    setFilters({});
    setPage(1);
  }

  function toggleFilter(group: string, value: string) {
    setFilters((current) => {
      const values = new Set(current[group] || []);
      if (values.has(value)) values.delete(value);
      else values.add(value);
      const next = { ...current };
      if (values.size) next[group] = [...values];
      else delete next[group];
      return next;
    });
    setPage(1);
  }

  function clear() {
    setQuery("");
    setFilters({});
    setPage(1);
  }

  const label = kind === "model" ? "models" : "data sources";
  const range =
    filtered.length === 0
      ? "No results"
      : `${start + 1}–${Math.min(start + pageSize, filtered.length)} of ${filtered.length}`;

  return (
    <section className="not-prose my-8" aria-label="Earth2Studio catalog">
      <div className="rounded-2xl border border-gray-200 bg-gray-50 p-4 dark:border-gray-700 dark:bg-gray-900">
        <div
          className="mb-4 inline-flex rounded-xl border border-gray-200 bg-white p-1 dark:border-gray-700 dark:bg-gray-950"
          role="tablist"
          aria-label="Catalog type"
        >
          {(["model", "data"] as const).map((value) => (
            <button
              key={value}
              type="button"
              role="tab"
              aria-selected={kind === value}
              className={`rounded-lg px-4 py-2 text-sm font-semibold transition ${
                kind === value
                  ? "bg-green-600 text-white shadow-sm"
                  : "text-gray-700 hover:bg-gray-100 dark:text-gray-200 dark:hover:bg-gray-800"
              }`}
              onClick={() => changeKind(value)}
            >
              {value === "model" ? "Models" : "Data Sources"}
            </button>
          ))}
        </div>
        <div className="flex flex-col gap-3 sm:flex-row">
          <label className="flex-1">
            <span className="sr-only">Search {label}</span>
            <input
              type="search"
              value={query}
              placeholder={`Search ${label}`}
              className="w-full rounded-xl border border-gray-300 bg-white px-4 py-2.5 text-gray-950 shadow-sm outline-none focus:border-green-600 focus:ring-2 focus:ring-green-600/20 dark:border-gray-600 dark:bg-gray-950 dark:text-white"
              onChange={(event) => {
                setQuery(event.target.value);
                setPage(1);
              }}
            />
          </label>
          <button
            type="button"
            className="rounded-xl border border-gray-300 bg-white px-4 py-2.5 text-sm font-semibold text-gray-700 hover:bg-gray-100 dark:border-gray-600 dark:bg-gray-950 dark:text-gray-200 dark:hover:bg-gray-800"
            onClick={clear}
          >
            Clear Filters
          </button>
        </div>
      </div>

      <div className="mt-6 grid gap-6 lg:grid-cols-[15rem_minmax(0,1fr)]">
        <aside className="space-y-5" aria-label={`${titleCase(label)} filters`}>
          {filterOrder[kind].map((group) =>
            options[group]?.length ? (
              <fieldset key={group}>
                <legend className="mb-2 text-sm font-semibold text-gray-950 dark:text-white">
                  {titleCase(group)}
                </legend>
                <div className="flex flex-wrap gap-2 lg:flex-col lg:items-start">
                  {options[group].map(({ value, count }) => {
                    const checked = (filters[group] || []).includes(value);
                    return (
                      <label
                        key={value}
                        className={`inline-flex cursor-pointer items-center gap-2 rounded-full border px-3 py-1.5 text-sm transition lg:w-full lg:rounded-lg ${
                          checked
                            ? "border-green-600 bg-green-50 text-green-900 dark:bg-green-950 dark:text-green-100"
                            : "border-gray-200 bg-white text-gray-700 hover:border-gray-400 dark:border-gray-700 dark:bg-gray-950 dark:text-gray-200"
                        }`}
                      >
                        <input
                          type="checkbox"
                          checked={checked}
                          className="accent-green-600"
                          onChange={() => toggleFilter(group, value)}
                        />
                        <span className="flex-1">{value}</span>
                        <span className="text-xs text-gray-500 dark:text-gray-400">
                          {count}
                        </span>
                      </label>
                    );
                  })}
                </div>
              </fieldset>
            ) : null,
          )}
        </aside>

        <div>
          <p className="mb-3 text-sm font-medium text-gray-600 dark:text-gray-300" aria-live="polite">
            {range} {label}
          </p>
          {visible.length ? (
            <div className="grid gap-4 xl:grid-cols-2">
              {visible.map((record) => (
                <article
                  key={`${record.title}-${record.url}`}
                  className="group rounded-2xl border border-gray-200 bg-white p-5 shadow-sm transition hover:-translate-y-0.5 hover:border-green-600 hover:shadow-md dark:border-gray-700 dark:bg-gray-950"
                >
                  <p className="mb-2 text-xs font-semibold uppercase tracking-wide text-green-700 dark:text-green-400">
                    {record.group}
                  </p>
                  <h3 className="m-0 text-lg font-semibold">
                    <a
                      href={record.url}
                      className="text-gray-950 no-underline group-hover:text-green-700 dark:text-white dark:group-hover:text-green-400"
                    >
                      {record.title}
                    </a>
                  </h3>
                  <p className="mt-2 text-sm leading-6 text-gray-600 dark:text-gray-300">
                    {record.summary}
                  </p>
                  <div className="mt-4 flex flex-wrap gap-2" aria-label="Metadata">
                    {record.chips.slice(1, 6).map((chip) => (
                      <span
                        key={chip}
                        className="rounded-full bg-gray-100 px-2.5 py-1 text-xs font-medium text-gray-700 dark:bg-gray-800 dark:text-gray-200"
                      >
                        {chip}
                      </span>
                    ))}
                  </div>
                </article>
              ))}
            </div>
          ) : (
            <div className="rounded-2xl border border-dashed border-gray-300 p-10 text-center dark:border-gray-700">
              <p className="font-semibold text-gray-950 dark:text-white">
                No catalog entries match these filters.
              </p>
              <button
                type="button"
                className="mt-3 text-sm font-semibold text-green-700 underline dark:text-green-400"
                onClick={clear}
              >
                Clear Filters
              </button>
            </div>
          )}

          {pageCount > 1 ? (
            <nav
              className="mt-6 flex items-center justify-between"
              aria-label="Catalog pages"
            >
              <button
                type="button"
                disabled={currentPage === 1}
                className="rounded-lg border border-gray-300 px-4 py-2 text-sm font-semibold disabled:cursor-not-allowed disabled:opacity-40 dark:border-gray-600"
                onClick={() => setPage(Math.max(1, currentPage - 1))}
              >
                Previous
              </button>
              <span className="text-sm text-gray-600 dark:text-gray-300">
                Page {currentPage} of {pageCount}
              </span>
              <button
                type="button"
                disabled={currentPage === pageCount}
                className="rounded-lg border border-gray-300 px-4 py-2 text-sm font-semibold disabled:cursor-not-allowed disabled:opacity-40 dark:border-gray-600"
                onClick={() => setPage(Math.min(pageCount, currentPage + 1))}
              >
                Next
              </button>
            </nav>
          ) : null}
        </div>
      </div>
    </section>
  );
}

export function toMarkdown(): string {
  const sections: string[] = [];
  for (const [kind, heading] of [
    ["model", "Models"],
    ["data", "Data Sources"],
  ] as const) {
    sections.push(`## ${heading}`, "");
    for (const record of records.filter((item) => item.kind === kind)) {
      sections.push(
        `- [${record.title}](${record.url}) — ${record.summary}`,
      );
    }
    sections.push("");
  }
  return sections.join("\n");
}
