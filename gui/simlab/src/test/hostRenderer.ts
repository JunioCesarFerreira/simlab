// An in-memory host for mounting real components in vitest (environment
// "vue-renderer"): no browser, but lifecycle, watchers and events run.
import { createRenderer, defineComponent, h, type Component } from "vue";

export interface HostNode {
  tag: string;
  parent: HostNode | null;
  children: HostNode[];
  text: string;
  props: Record<string, unknown>;
}

const node = (tag = "", text = ""): HostNode => ({ tag, parent: null, children: [], text, props: {} });

function remove(child: HostNode) {
  const siblings = child.parent?.children;
  if (siblings) siblings.splice(siblings.indexOf(child), 1);
  child.parent = null;
}

function insert(el: HostNode, parent: HostNode, anchor?: HostNode | null) {
  if (el.parent) remove(el);
  el.parent = parent;
  parent.children.splice(anchor ? parent.children.indexOf(anchor) : parent.children.length, 0, el);
}

const renderer = createRenderer<HostNode, HostNode>({
  createElement: (tag) => node(String(tag)),
  createText: (text) => node("#text", text),
  createComment: () => node("#comment"),
  setText: (el, text) => { el.text = text; },
  setElementText: (el, text) => { el.text = text; },
  parentNode: (el) => el.parent,
  nextSibling: (el) => el.parent?.children[el.parent.children.indexOf(el) + 1] ?? null,
  patchProp: (el, key, _previous, value) => { el.props[key] = value; },
  remove,
  insert,
  // Hoisted static markup arrives as one string; kept as its text.
  insertStaticContent: (content, parent, anchor) => {
    const el = node("#static", content.replace(/<[^>]+>/g, " "));
    insert(el, parent, anchor);
    return [el, el];
  },
});

const unmounts: (() => void)[] = [];

/** Mount a component with these props; undo with {@link unmountAll}. */
export function mount(component: Component, props: Record<string, unknown> = {}): HostNode {
  const root = node("root");
  const app = renderer.createApp(defineComponent({ setup: () => () => h(component, props) }));
  app.mount(root);
  unmounts.push(() => app.unmount());
  return root;
}

export function unmountAll(): void {
  unmounts.splice(0).forEach((unmount) => unmount());
}

export const textOf = (el: HostNode): string =>
  (el.text + el.children.map(textOf).join(" ")).replace(/\s+/g, " ").trim();
export const walk = (el: HostNode): HostNode[] => [el, ...el.children.flatMap(walk)];
export const selects = (root: HostNode): HostNode[] => walk(root).filter((el) => el.tag === "select");
export const optionValues = (select: HostNode): string[] =>
  select.children.filter((c) => c.tag === "option").map((c) => c.props.value as string);

/** Fire a select's change (or v-model) handler with this value. */
export function change(select: HostNode, value: string): void {
  const handler = (select.props.onChange ?? select.props["onUpdate:modelValue"]) as (e: unknown) => void;
  handler({ target: { value } });
}

export function buttonWithText(root: HostNode, label: string): HostNode {
  const match = walk(root).find((el) => el.tag === "button" && textOf(el).includes(label));
  if (!match) throw new Error(`no button matching ${label}`);
  return match;
}

export function click(el: HostNode): void {
  (el.props.onClick as () => void)();
}
