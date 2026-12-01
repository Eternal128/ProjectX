// Print paper.html to seen_or_solved.pdf with the preinstalled Chromium (called by build.py).
const { chromium } = require('playwright');
const path = require('path');
(async () => {
  const here = __dirname;
  const b = await chromium.launch();
  const page = await b.newPage();
  await page.goto('file://' + path.join(here, 'paper.html'), { waitUntil: 'networkidle' });
  await page.pdf({
    path: path.join(here, 'seen_or_solved.pdf'), printBackground: true, preferCSSPageSize: true,
  });
  await b.close();
})();
