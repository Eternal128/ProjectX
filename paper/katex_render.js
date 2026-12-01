// Render pandoc's math spans to static KaTeX HTML so equations print as LaTeX (called by build.py).
const fs = require('fs');
const path = require('path');
const katex = require('katex');
const file = process.argv[2];
let html = fs.readFileSync(file, 'utf8');
const unescape = s => s.replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&quot;/g, '"').replace(/&#39;/g, "'").replace(/&amp;/g, '&');
html = html.replace(/<span\s+class="math (inline|display)">([\s\S]*?)<\/span>/g, (_, kind, tex) => {
  let t = unescape(tex).trim();
  t = t.replace(/^\\\(|\\\)$/g, '').replace(/^\\\[|\\\]$/g, '');
  return katex.renderToString(t, { displayMode: kind === 'display', throwOnError: true, strict: 'ignore' });
});
// drop pandoc's client-side KaTeX loader and link the local stylesheet (fonts resolve next to it)
html = html.replace(/<script[^>]*katex[^>]*><\/script>/g, '').replace(/<script>[\s\S]*?mathElements[\s\S]*?<\/script>/g, '');
html = html.replace(/<link[^>]*katex[^>]*>/g, '');
const css = 'file://' + path.join(path.dirname(require.resolve('katex')), 'katex.min.css');
html = html.replace('</head>', `<link rel="stylesheet" href="${css}">\n</head>`);
fs.writeFileSync(file, html);
