// SumAI Web. `npm start` stays the entry point; the application lives in src/.
require('dotenv').config({quiet: true});

import('./src/main.mjs').then(m => m.start()).catch(error => {
  console.error(JSON.stringify({event: 'start_failed', reason: String(error?.message ?? error).slice(0, 200)}));
  process.exitCode = 1;
});
