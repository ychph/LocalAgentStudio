export async function copyText(text, button) {
  try {
    await navigator.clipboard.writeText(text);
    const label = button.textContent;
    button.textContent = '已复制';
    setTimeout(() => { button.textContent = label; }, 1300);
  } catch {
    button.textContent = '复制失败，请手动选择';
  }
}

function highlight(code, content, language) {
  if (!/^(?:py(?:thon)?|js|javascript|ts|typescript|json|powershell|bash|sh)$/i.test(language)) {
    code.textContent = content;
    return;
  }
  const pattern = /(?:#[^\n]*|\/\/[^\n]*)|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\b(?:def|return|if|else|elif|for|in|while|import|from|print|class|const|let|function|async|await|True|False|None|true|false|null|try|except|throw|new)\b/g;
  let cursor = 0;
  for (const token of content.matchAll(pattern)) {
    code.append(content.slice(cursor, token.index));
    const span = document.createElement('span');
    span.className = /^[#/]/.test(token[0]) ? 'token-comment' : /^["']/.test(token[0]) ? 'token-string' : 'token-key';
    span.textContent = token[0];
    code.append(span);
    cursor = token.index + token[0].length;
  }
  code.append(content.slice(cursor));
}

function appendInline(parent, text) {
  const pattern = /(\\[\\`*_~#[\]()]|\x60[^\x60\n]+\x60|\*\*\*[^*\n]+\*\*\*|\*\*[^*\n]+\*\*|(?<![\p{L}\p{N}_])__[^_\n]+__(?![\p{L}\p{N}_])|\*[^*\n]+\*|~~[^~\n]+~~|\[[^\]\n]+\]\(https?:\/\/[^\s)]+\)|https?:\/\/[^\s<>"，。；！？、）]+)/gu;
  let cursor = 0;
  for (const match of text.matchAll(pattern)) {
    parent.append(text.slice(cursor, match.index));
    const token = match[0];
    let element;
    if (token.startsWith('\\')) {
      parent.append(token.slice(1));
      cursor = match.index + token.length;
      continue;
    } else if (token.startsWith('\x60')) {
      element = document.createElement('code');
      element.textContent = token.slice(1, -1);
    } else if (token.startsWith('[')) {
      const separator = token.lastIndexOf('](');
      element = document.createElement('a');
      element.textContent = token.slice(1, separator);
      element.href = token.slice(separator + 2, -1);
      element.target = '_blank';
      element.rel = 'noopener noreferrer';
    } else if (token.startsWith('http')) {
      const address = token.replace(/[.,;!?)]+$/, '');
      element = document.createElement('a');
      element.textContent = address;
      element.href = address;
      element.target = '_blank';
      element.rel = 'noopener noreferrer';
      parent.append(element, token.slice(address.length));
      cursor = match.index + token.length;
      continue;
    } else if (token.startsWith('***')) {
      element = document.createElement('strong');
      const emphasis = document.createElement('em');
      appendInline(emphasis, token.slice(3, -3));
      element.append(emphasis);
    } else {
      const doubled = token[0] === token[1];
      element = document.createElement(token[0] === '~' ? 'del' : doubled ? 'strong' : 'em');
      const width = doubled ? 2 : 1;
      appendInline(element, token.slice(width, -width));
    }
    parent.append(element);
    cursor = match.index + token.length;
  }
  parent.append(text.slice(cursor));
}

export function renderAnswer(parent, text) {
  const lines = text
    .replace(/^\s*(?:(?:<\|im_start\|>assistant|<\|assistant\|>|<think>[\s\S]*?<\/think>|<\/think>)\s*)+/i, '')
    .replace(/(?:(?:<\|im_end\|>|<\|endoftext\|>|<\|eot_id\|>)\s*)+$/, '')
    .split(/\r?\n/);
  let paragraph = [];
  let list;
  const tableCells = line => line.trim().replace(/^\||\|$/g, '').split('|').map(cell => cell.trim());
  function flushParagraph() {
    if (!paragraph.length) return;
    const node = document.createElement('p');
    appendInline(node, paragraph.join('\n'));
    parent.append(node);
    paragraph = [];
  }
  for (let index = 0; index < lines.length; index++) {
    const line = lines[index];
    const fence = /^\s{0,3}(\x60{3,}|~{3,})[ \t]*([\w.+#-]*)[ \t]*$/.exec(line);
    const heading = /^\s{0,3}(#{1,6})(?:\s+|(?=\p{Script=Han}))(.+?)(?:\s+#+)?$/u.exec(line);
    const item = /^\s{0,3}(?:([-+*]|\d+[.)])\s+|(\d+[、．）])\s*)(.+)$/.exec(line);
    const rule = /^\s{0,3}(?:-{3,}|\*{3,}|_{3,})\s*$/.test(line);
    const divider = lines[index + 1];
    const header = line.includes('|') ? tableCells(line) : [];
    const tableStart = header.length > 1 && divider?.includes('|') &&
      tableCells(divider).length === header.length &&
      tableCells(divider).every(cell => /^:?-{3,}:?$/.test(cell));
    if (!line.trim() || fence || heading || item || rule || tableStart ||
        /^\s{0,3}>\s?/.test(line)) flushParagraph();
    if (!item) list = undefined;
    if (fence) {
      const codeLines = [];
      const end = new RegExp('^\\s{0,3}' + fence[1][0] + '{' + fence[1].length + ',}\\s*$');
      while (++index < lines.length && !end.test(lines[index])) codeLines.push(lines[index]);
      const pre = document.createElement('pre');
      const code = document.createElement('code');
      const content = codeLines.join('\n');
      highlight(code, content, fence[2]);
      const box = document.createElement('div');
      box.className = 'code-box';
      const bar = document.createElement('div');
      bar.className = 'code-bar';
      const button = document.createElement('button');
      button.className = 'text';
      button.textContent = '复制代码';
      button.onclick = () => copyText(content, button);
      bar.append(fence[2] || '代码', button);
      pre.append(code);
      box.append(bar, pre);
      parent.append(box);
    } else if (rule) {
      parent.append(document.createElement('hr'));
    } else if (tableStart) {
      const wrapper = document.createElement('div');
      wrapper.className = 'table-scroll';
      const table = document.createElement('table');
      const head = document.createElement('thead');
      const body = document.createElement('tbody');
      function appendRow(section, tag, cells) {
        const row = document.createElement('tr');
        for (const cell of cells) {
          const node = document.createElement(tag);
          appendInline(node, cell);
          row.append(node);
        }
        section.append(row);
      }
      appendRow(head, 'th', header);
      index++;
      while (lines[index + 1]?.includes('|')) {
        const cells = tableCells(lines[index + 1]);
        if (cells.length !== header.length) break;
        appendRow(body, 'td', cells);
        index++;
      }
      table.append(head, body);
      wrapper.append(table);
      parent.append(wrapper);
    } else if (heading) {
      const node = document.createElement('h' + Math.min(heading[1].length + 2, 5));
      appendInline(node, heading[2]);
      parent.append(node);
    } else if (item) {
      const marker = item[1] || item[2];
      const ordered = /^\d/.test(marker);
      const tag = ordered ? 'ol' : 'ul';
      if (!list || list.localName !== tag) {
        list = document.createElement(tag);
        if (ordered) list.start = Number.parseInt(marker, 10);
        parent.append(list);
      }
      const node = document.createElement('li');
      appendInline(node, item[3]);
      list.append(node);
    } else if (/^\s{0,3}>\s?/.test(line)) {
      const node = document.createElement('blockquote');
      appendInline(node, line.replace(/^\s{0,3}>\s?/, ''));
      parent.append(node);
    } else if (line.trim()) {
      paragraph.push(line);
    }
  }
  flushParagraph();
}
