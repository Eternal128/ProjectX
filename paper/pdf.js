// Print paper.html to seen_or_solved.pdf with the preinstalled Chromium (called by build.py).
const { chromium } = require('playwright');
const path = require('path');
(async () => {
  const here = __dirname;
  const b = await chromium.launch();
  const page = await b.newPage();
  await page.goto('file://' + path.join(here, 'paper.html'), { waitUntil: 'networkidle' });
  await page.pdf({
    path: path.join(here, 'seen_or_solved.pdf'), format: 'Letter', printBackground: true,
    margin: { top: '1in', bottom: '1in', left: '1.5in', right: '1.5in' },
    displayHeaderFooter: true, headerTemplate: '<span></span>',
    footerTemplate: '<div style="width:100%;text-align:center;font:9pt Liberation Serif,serif;color:#444"><span class="pageNumber"></span></div>',
  });
  await b.close();
})();
