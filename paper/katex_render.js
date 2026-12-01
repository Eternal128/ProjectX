// Typeset pandoc's math spans (called by build.py).
//
// Display equations are rendered to static KaTeX HTML, so they print as LaTeX. Inline math is set as
// plain Unicode text in the body font (italic letters, real sub- and superscripts), as LaTeX's Times
// math does: it reads the same, and the PDF's text layer then carries ordinary characters (δ, θ, τ̂, ×)
// that every PDF reader and text extractor decodes, instead of glyphs from KaTeX's own fonts. An
// inline expression the converter does not know falls back to KaTeX, so nothing is ever dropped.
const fs = require('fs');
const path = require('path');
const katex = require('katex');
const file = process.argv[2];
let html = fs.readFileSync(file, 'utf8');
const unescape = s => s.replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&quot;/g, '"').replace(/&#39;/g, "'").replace(/&amp;/g, '&');
const esc = s => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

const SYM = { delta: 'δ', theta: 'θ', tau: 'τ', pi: 'π', sigma: 'σ', Delta: 'Δ', mu: 'μ', alpha: 'α', beta: 'β' };
const OPS = { approx: '≈', le: '≤', ge: '≥', sim: '∼', times: '×', in: '∈', lfloor: '⌊', rfloor: '⌋', dots: '…', ldots: '…', cdot: '·' };
// accents are drawn as a spacing mark placed over the letter: combining accents sit off-centre on italic Greek
const ACC = { hat: 'ˆ', widehat: 'ˆ', bar: '¯', overline: '¯', tilde: '˜' };
const FUN = new Set(['log', 'exp', 'max', 'min']);
const REL = new Set(['=', '<', '>', '+', '≈', '≤', '≥', '∼', '×', '∈']);

class Unknown extends Error {}

function inline(tex) {
  let i = 0;
  const peek = () => tex[i];
  function group() {            // {...} or a single token
    while (tex[i] === ' ') i++;
    if (tex[i] === '{') { i++; const out = seq('}'); i++; return out; }
    return atom();
  }
  function atom() {
    const c = tex[i];
    if (c === undefined) throw new Unknown('end');
    if (c === '\\') {
      const m = /^\\([A-Za-z]+|.)/.exec(tex.slice(i));
      i += m[0].length;
      const name = m[1];
      if (SYM[name]) return /^[A-Z]/.test(name) ? SYM[name] : `<i>${SYM[name]}</i>`;
      if (OPS[name]) return REL.has(OPS[name]) ? ` ${OPS[name]} ` : OPS[name];
      if (ACC[name]) { const g = group(); return g.replace(/(<i>)?([^<\s])(<\/i>)?/, (_, a, ch, b) => `<span class="acc"><span class="mk">${ACC[name]}</span><span class="b">${a || ''}${ch}${b || ''}</span></span>`); }
      if (FUN.has(name)) return `\u2009${name}\u2009`;
      if (name === 'mathrm' || name === 'text') return group().replace(/<\/?i>/g, '');
      if (name === 'mathcal') return group().replace(/<\/?i>/g, '');   // plain letter: some extractors drop astral-plane glyphs such as U+1D4A9
      if (name === 'frac') { const a = group(), b = group(); return `${a}/${b}`; }
      if (name === 'sum') return '\u2009Σ';
      if (name === ',' || name === ';' || name === ' ') return ' ';
      throw new Unknown(name);
    }
    i++;
    if (/[A-Za-z]/.test(c)) return `<i>${c}</i>`;
    if (c === '-') return ' − ';
    if (REL.has(c)) return ` ${esc(c)} `;
    if (c === '{' || c === '}') throw new Unknown('brace');
    return esc(c);
  }
  function seq(stop) {
    let out = '';
    while (i < tex.length && tex[i] !== stop) {
      if (tex[i] === ' ') { i++; continue; }
      if (tex[i] === '_') { i++; out += `<sub>${group()}</sub>`; continue; }
      if (tex[i] === '^') { i++; out += `<sup>${group()}</sup>`; continue; }
      // a minus with nothing, an open bracket, a comma or a relation before it is unary: no spaces
      if (tex[i] === '-' && (out === '' || /[(,\u2009]$/.test(out))) { i++; out += '−'; continue; }
      out += atom();
    }
    return out;
  }
  const out = seq(undefined).replace(/^ − /, '−').replace(/([(,=] ?) − /g, '$1−');
  const plain = out.replace(/<[^>]+>/g, '');
  return `<span class="m${plain.length > 22 ? ' long' : ''}">${out.trim()}</span>`;
}

html = html.replace(/<span\s+class="math (inline|display)">([\s\S]*?)<\/span>/g, (_, kind, tex) => {
  let t = unescape(tex).trim().replace(/^\\\(|\\\)$/g, '').replace(/^\\\[|\\\]$/g, '');
  if (kind === 'inline') {
    try { return inline(t); } catch (e) { if (!(e instanceof Unknown)) throw e; }
  }
  return katex.renderToString(t, { displayMode: kind === 'display', throwOnError: true, strict: 'ignore', output: 'html' });
});
// drop pandoc's client-side KaTeX loader and link the local stylesheet (fonts resolve next to it)
html = html.replace(/<script[^>]*katex[^>]*><\/script>/g, '').replace(/<script>[\s\S]*?mathElements[\s\S]*?<\/script>/g, '');
html = html.replace(/<link[^>]*katex[^>]*>/g, '');
const css = 'file://' + path.join(path.dirname(require.resolve('katex')), 'katex.min.css');
html = html.replace('</head>', `<link rel="stylesheet" href="${css}">\n</head>`);
fs.writeFileSync(file, html);
