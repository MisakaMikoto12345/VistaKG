const glyphs = {
  PER: '<circle cx="12" cy="7.5" r="3.7"/><path d="M4.8 20v-1a7.3 5 0 0 1 14.4 0v1Z"/>',
  EVT: '<path d="M5 21V4c5-5 9 5 15 0v10c-6 5-10-5-15 0"/>',
  ORG: '<path d="m2 8 10-5 10 5v1H2ZM5 12v6m4.7-6v6m4.6-6v6m4.7-6v6M2 21h20"/>',
  LOC: '<path d="M20 10c0 5.2-8 12-8 12S4 15.2 4 10a8 8 0 1 1 16 0Z"/><circle cx="12" cy="10" r="2.9"/>',
  TIME: '<circle cx="12" cy="12" r="9"/><path d="M12 6v6l4 2"/>',
  THI: '<path d="M9 18c0-4-4-4-4-9a7 7 0 1 1 14 0c0 5-4 5-4 9H9Zm1 3h4m-2-4v-6m-2-1 2 1 2-1"/>',
  DOC: '<path d="M2 4q5-2 10 1 5-3 10-1v15q-5-2-10 1-5-3-10-1ZM12 5v15"/>',
  network: '<circle cx="12" cy="5" r="3"/><circle cx="5" cy="18" r="3"/><circle cx="19" cy="18" r="3"/><path d="m10 8-4 7m8-7 4 7M8 18h8"/>',
  search: '<circle cx="10" cy="10" r="7"/><path d="m16 16 5 5"/>',
  download: '<path d="M4 16v4h16v-4M12 3v12m-5-5 5 5 5-5"/>',
  plus: '<path d="M5 12h14M12 5v14"/>', minus:'<path d="M5 12h14"/>',
  layers: '<path d="m2 7 10-5 10 5-10 5ZM2 12l10 5 10-5M2 17l10 5 10-5"/>',
  paper: '<path d="M5 3h10l4 4v14H5ZM14 3v5h5M9 12h6m-6 4h5"/>',
  schema: '<rect x="9" y="2" width="6" height="6" rx="1"/><rect x="2" y="16" width="6" height="6" rx="1"/><rect x="16" y="16" width="6" height="6" rx="1"/><path d="M5 16v-4h14v4m-7-8v4"/>',
  help: '<circle cx="12" cy="12" r="9"/><path d="M9 9a3 3 0 1 1 5 2l-2 2v1m0 3h.01"/>',
  git: '<path d="M8 21v-4c-5-1-5-7-3-9 0-1-1-3 0-5l4 2h6l4-2c1 2 0 4 0 5 2 2 2 8-3 9v4M8 19c-4 2-4-3-6-3"/>',
  filter: '<path d="M3 7h3m4 0h11M3 17h11m4 0h3"/><circle cx="8" cy="7" r="2.2"/><circle cx="16" cy="17" r="2.2"/>',
  expand: '<path d="M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6"/>',
  locate: '<circle cx="12" cy="12" r="7.5"/><circle cx="12" cy="12" r="2"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2"/>',
  close: '<path d="m6 6 12 12M18 6 6 18"/>', next: '<path d="m9 6 6 6-6 6"/>',
  arrow:'<path d="M3 12h17m-6-6 6 6-6 6"/>', left:'<path d="M21 12H4m6-6-6 6 6 6"/>',
  open:'<path d="M13 4h7v7m0-7-11 11M9 5H4v15h15v-5"/>',
  info:'<rect x="3" y="3" width="18" height="18" rx="3"/><path d="M14 3v18M7 8h3m-3 4h3"/>'
};
function ico(key,size=18) {
  return `<svg width="${size}" height="${size}" viewBox="0 0 24 24" aria-hidden="true" fill="none"
    stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">${glyphs[key] || glyphs.network}</svg>`;
}
document.querySelectorAll('[data-i]').forEach(e => e.replaceWith(document.createRange().createContextualFragment(ico(e.dataset.i))));
