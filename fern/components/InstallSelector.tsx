import { useEffect, useMemo, useState } from "react";

import { installOptions } from "./install-options";

type Choice = { id: string; label: string; description?: string };
type Note = string | { text?: string; href?: string; label?: string };
type InstallItem = {
  id: string;
  label: string;
  extra?: string | null;
  summary: string;
  warnings?: readonly Note[];
  notes?: readonly Note[];
  preinstall?: Record<
    string,
    readonly string[] | Record<string, readonly string[]>
  >;
};
type Category = Choice & {
  items: readonly InstallItem[];
  warnings?: readonly Note[];
};
type InstallData = {
  defaults: {
    manager: string;
    source: string;
    sources?: Record<string, string>;
    category: string;
    item: string;
  };
  package: {
    name: string;
    github: string;
    release_ref: string;
    main_ref: string;
  };
  managers: readonly Choice[];
  sources: readonly Choice[];
  command_templates: Record<string, Record<string, string>>;
  categories: readonly Category[];
  warnings?: readonly Note[];
  notes?: readonly Note[];
};
type State = {
  manager: string;
  source: string;
  category: string;
  item: string;
};
type Props = { compact?: boolean };

const data = installOptions as unknown as InstallData;

function defaultSource(manager: string) {
  return data.defaults.sources?.[manager] || data.defaults.source;
}

function initialState(): State {
  const fallback = {
    manager: data.defaults.manager,
    source: defaultSource(data.defaults.manager),
    category: data.defaults.category,
    item: data.defaults.item,
  };
  if (typeof window === "undefined") return fallback;
  const params = new URLSearchParams(window.location.search);
  const manager = data.managers.some((item) => item.id === params.get("method"))
    ? params.get("method")!
    : fallback.manager;
  const source = data.sources.some((item) => item.id === params.get("source"))
    ? params.get("source")!
    : defaultSource(manager);
  const category = data.categories.some((item) => item.id === params.get("category"))
    ? params.get("category")!
    : fallback.category;
  const selectedCategory =
    data.categories.find((item) => item.id === category) || data.categories[0];
  const item = selectedCategory.items.some((entry) => entry.id === params.get("item"))
    ? params.get("item")!
    : selectedCategory.items[0].id;
  return { manager, source, category, item };
}

function requirement(item: InstallItem) {
  return item.extra ? `${data.package.name}[${item.extra}]` : data.package.name;
}

function renderTemplate(template: string, item: InstallItem) {
  return template
    .replaceAll("{requirement}", requirement(item))
    .replaceAll("{github}", data.package.github)
    .replaceAll("{release_ref}", data.package.release_ref)
    .replaceAll("{main_ref}", data.package.main_ref)
    .replaceAll("{ref}", data.package.release_ref);
}

function noteText(note: Note) {
  return typeof note === "string" ? note : note.text || note.label || note.href || "";
}

function NoteList({
  title,
  notes,
  warning = false,
}: {
  title: string;
  notes: readonly Note[];
  warning?: boolean;
}) {
  if (!notes.length) return null;
  return (
    <div
      className={`rounded-xl border p-4 ${
        warning
          ? "border-amber-300 bg-amber-50 text-amber-950 dark:border-amber-700 dark:bg-amber-950 dark:text-amber-100"
          : "border-blue-200 bg-blue-50 text-blue-950 dark:border-blue-800 dark:bg-blue-950 dark:text-blue-100"
      }`}
    >
      <p className="m-0 text-sm font-semibold">{title}</p>
      <ul className="mb-0 mt-2 space-y-1 pl-5 text-sm">
        {notes.map((note, index) => (
          <li key={`${noteText(note)}-${index}`}>
            {noteText(note)}
            {typeof note !== "string" && note.href ? (
              <>
                {" "}
                <a className="font-semibold underline" href={note.href}>
                  {note.label || note.href}
                </a>
              </>
            ) : null}
          </li>
        ))}
      </ul>
    </div>
  );
}

function Command({
  title,
  commands,
  copied,
  onCopy,
}: {
  title: string;
  commands: readonly string[];
  copied: boolean;
  onCopy: () => void;
}) {
  if (!commands.length) return null;
  return (
    <section className="overflow-hidden rounded-xl border border-gray-200 bg-gray-950 text-white dark:border-gray-700">
      <div className="flex items-center justify-between border-b border-gray-700 px-4 py-2">
        <h3 className="m-0 text-sm font-semibold text-white">{title}</h3>
        <button
          type="button"
          className="rounded-md border border-gray-600 px-2.5 py-1 text-xs font-semibold hover:bg-gray-800"
          onClick={onCopy}
        >
          {copied ? "Copied" : "Copy"}
        </button>
      </div>
      <pre className="m-0 overflow-x-auto p-4 text-sm">
        <code>{commands.join("\n")}</code>
      </pre>
    </section>
  );
}

export function InstallSelector({ compact = false }: Props) {
  const defaults = initialState();
  const [manager, setManager] = useState(data.defaults.manager);
  const [source, setSource] = useState(defaultSource(data.defaults.manager));
  const [categoryId, setCategoryId] = useState(data.defaults.category);
  const [itemId, setItemId] = useState(data.defaults.item);
  const [hydrated, setHydrated] = useState(false);
  const [copied, setCopied] = useState("");

  const category = useMemo(
    () => data.categories.find((entry) => entry.id === categoryId) || data.categories[0],
    [categoryId],
  );
  const item = useMemo(
    () => category.items.find((entry) => entry.id === itemId) || category.items[0],
    [category, itemId],
  );
  const command = renderTemplate(data.command_templates[source][manager], item);
  const preinstallValue = item.preinstall?.[manager];
  const preinstall = Array.isArray(preinstallValue)
    ? preinstallValue
    : preinstallValue?.[source] || preinstallValue?.default || [];
  const warnings = [...(data.warnings || []), ...(category.warnings || []), ...(item.warnings || [])];
  const notes = [...(data.notes || []), ...(item.notes || [])];

  useEffect(() => {
    setManager(defaults.manager);
    setSource(defaults.source);
    setCategoryId(defaults.category);
    setItemId(defaults.item);
    setHydrated(true);
  }, []);

  useEffect(() => {
    if (!hydrated || typeof window === "undefined") return;
    const params = new URLSearchParams(window.location.search);
    params.set("method", manager);
    params.set("source", source);
    params.set("category", category.id);
    params.set("item", item.id);
    window.history.replaceState(
      null,
      "",
      `${window.location.pathname}?${params.toString()}${window.location.hash}`,
    );
  }, [category.id, hydrated, item.id, manager, source]);

  async function copy(name: string, commands: readonly string[]) {
    const text = commands.join("\n");
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(text);
    } else {
      const textarea = document.createElement("textarea");
      textarea.value = text;
      textarea.setAttribute("readonly", "");
      textarea.style.position = "fixed";
      textarea.style.left = "-9999px";
      document.body.appendChild(textarea);
      textarea.select();
      document.execCommand("copy");
      textarea.remove();
    }
    setCopied(name);
    window.setTimeout(() => setCopied(""), 1400);
  }

  function chooseCategory(value: string) {
    const next = data.categories.find((entry) => entry.id === value) || data.categories[0];
    setCategoryId(next.id);
    setItemId(next.items[0].id);
  }

  return (
    <section className="not-prose my-8" id="install-command" aria-label="Install command selector">
      <div className="grid gap-6 rounded-2xl border border-gray-200 bg-gray-50 p-5 dark:border-gray-700 dark:bg-gray-900 lg:grid-cols-[minmax(0,0.85fr)_minmax(0,1.15fr)]">
        <div className="space-y-5">
          <fieldset>
            <legend className="mb-2 text-sm font-semibold text-gray-950 dark:text-white">
              Package Manager
            </legend>
            <div className="grid grid-cols-2 gap-2">
              {data.managers.map((choice) => (
                <button
                  key={choice.id}
                  type="button"
                  aria-pressed={manager === choice.id}
                  className={`rounded-xl border p-3 text-left transition ${
                    manager === choice.id
                      ? "border-green-600 bg-green-50 text-green-950 dark:bg-green-950 dark:text-green-100"
                      : "border-gray-200 bg-white text-gray-700 hover:border-gray-400 dark:border-gray-700 dark:bg-gray-950 dark:text-gray-200"
                  }`}
                  onClick={() => {
                    setManager(choice.id);
                    setSource(defaultSource(choice.id));
                  }}
                >
                  <span className="block font-semibold">{choice.label}</span>
                  <span className="mt-1 block text-xs opacity-75">{choice.description}</span>
                </button>
              ))}
            </div>
          </fieldset>

          <fieldset>
            <legend className="mb-2 text-sm font-semibold text-gray-950 dark:text-white">
              Package Source
            </legend>
            <div className="flex flex-wrap gap-2">
              {data.sources.map((choice) => (
                <button
                  key={choice.id}
                  type="button"
                  aria-pressed={source === choice.id}
                  className={`rounded-full border px-3 py-1.5 text-sm font-medium ${
                    source === choice.id
                      ? "border-green-600 bg-green-600 text-white"
                      : "border-gray-300 bg-white text-gray-700 dark:border-gray-600 dark:bg-gray-950 dark:text-gray-200"
                  }`}
                  onClick={() => setSource(choice.id)}
                >
                  {choice.label}
                </button>
              ))}
            </div>
          </fieldset>

          <label className="block">
            <span className="mb-2 block text-sm font-semibold text-gray-950 dark:text-white">
              Component Category
            </span>
            <select
              value={category.id}
              className="w-full rounded-xl border border-gray-300 bg-white px-3 py-2.5 text-gray-950 dark:border-gray-600 dark:bg-gray-950 dark:text-white"
              onChange={(event) => chooseCategory(event.target.value)}
            >
              {data.categories.map((entry) => (
                <option key={entry.id} value={entry.id}>
                  {entry.label}
                </option>
              ))}
            </select>
          </label>

          <label className="block">
            <span className="mb-2 block text-sm font-semibold text-gray-950 dark:text-white">
              Install Target
            </span>
            <select
              value={item.id}
              className="w-full rounded-xl border border-gray-300 bg-white px-3 py-2.5 text-gray-950 dark:border-gray-600 dark:bg-gray-950 dark:text-white"
              onChange={(event) => setItemId(event.target.value)}
            >
              {category.items.map((entry) => (
                <option key={entry.id} value={entry.id}>
                  {entry.label}
                </option>
              ))}
            </select>
          </label>
        </div>

        <div className="space-y-4">
          <div>
            <p className="m-0 text-xs font-semibold uppercase tracking-wide text-green-700 dark:text-green-400">
              {category.label}
            </p>
            <h3 className="mb-1 mt-1 text-xl font-semibold text-gray-950 dark:text-white">
              {item.label}
            </h3>
            <p className="m-0 text-sm leading-6 text-gray-600 dark:text-gray-300">
              {item.summary}
            </p>
          </div>
          {!compact ? <NoteList title="Warnings" notes={warnings} warning /> : null}
          {!compact ? <NoteList title="Notes" notes={notes} /> : null}
          <Command
            title="Pre-Install Steps"
            commands={preinstall}
            copied={copied === "preinstall"}
            onCopy={() => copy("preinstall", preinstall)}
          />
          <Command
            title="Install Command"
            commands={[command]}
            copied={copied === "install"}
            onCopy={() => copy("install", [command])}
          />
          {compact ? (
            <a
              href="/earth2studio/install"
              className="inline-block text-sm font-semibold text-green-700 underline dark:text-green-400"
            >
              Open the complete installation guide
            </a>
          ) : null}
        </div>
      </div>
    </section>
  );
}

export function toMarkdown(): string {
  const output = [
    "Choose an Earth2Studio optional dependency group and install it with `uv` or `pip`.",
    "",
  ];
  for (const category of data.categories) {
    output.push(`### ${category.label}`, "", "| Target | Extra | Description |", "| --- | --- | --- |");
    for (const item of category.items) {
      output.push(`| ${item.label} | \`${item.extra || "none"}\` | ${item.summary} |`);
    }
    output.push("");
  }
  return output.join("\n");
}
