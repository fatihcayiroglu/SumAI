// Runs before first paint so a saved light theme does not flash dark.
try {
  const saved = localStorage.getItem('sumai_theme');
  if (saved === 'light' || saved === 'dark') document.documentElement.dataset.theme = saved;
} catch { /* storage blocked: keep the default theme */ }
