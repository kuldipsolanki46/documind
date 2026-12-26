// Restricted Markdown-like renderer. Never inserts untrusted HTML.
function inlineAnswer(parent, text) {
  const pattern = /(\*\*[^*\n]+\*\*|`[^`\n]+`)/g;
  let last = 0;
  for (const match of text.matchAll(pattern)) {
    parent.append(document.createTextNode(text.slice(last, match.index)));
    const bold = match[0].startsWith('**');
    const node = document.createElement(bold ? 'strong' : 'code');
    node.textContent = bold ? match[0].slice(2, -2) : match[0].slice(1, -1);
    parent.append(node);
    last = match.index + match[0].length;
  }
  parent.append(document.createTextNode(text.slice(last)));
}
function renderAnswer(target, text) {
  target.replaceChildren();
  let list = null;
  for (const line of String(text).split(/\r?\n/)) {
    const numbered = line.match(/^\s*\d+\.\s+(.+)$/);
    const bullet = line.match(/^\s*[-*]\s+(.+)$/);
    if (numbered || bullet) {
      const tag = numbered ? 'OL' : 'UL';
      if (!list || list.tagName !== tag) {
        list = document.createElement(tag.toLowerCase());
        target.append(list);
      }
      const item = document.createElement('li');
      inlineAnswer(item, (numbered || bullet)[1]);
      list.append(item);
    } else {
      list = null;
      if (!line.trim()) continue;
      const p = document.createElement('p');
      inlineAnswer(p, line);
      target.append(p);
    }
  }
}
