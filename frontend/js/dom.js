const SVG = "http://www.w3.org/2000/svg";

/** Make an element. Text always goes in as text, so nothing from outside can become markup. */
export function el(tag, { className, text, ...attributes } = {}, children = []) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  node.append(...children);
  return node;
}

/** One of the <symbol>s in index.html. */
export function icon(name) {
  const svg = document.createElementNS(SVG, "svg");
  svg.setAttribute("class", "icon");
  svg.setAttribute("aria-hidden", "true");
  const use = document.createElementNS(SVG, "use");
  use.setAttribute("href", `#i-${name}`);
  svg.append(use);
  return svg;
}

export function button(options, children, onClick) {
  const node = el("button", { type: "button", ...options }, children);
  node.addEventListener("click", onClick);
  return node;
}
