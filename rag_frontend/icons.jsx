// Minimal icon set drawn as inline SVGs.
// Stroke-based, 1.5px, currentColor — designed to match the editorial UI.

const Icon = ({ d, size = 16, stroke = 1.5, fill = 'none', children }) => (
  <svg width={size} height={size} viewBox="0 0 24 24" fill={fill}
       stroke="currentColor" strokeWidth={stroke}
       strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
    {d ? <path d={d} /> : children}
  </svg>
);

const IconChat   = (p) => <Icon {...p} d="M21 12a8 8 0 0 1-8 8H7l-4 3v-7a8 8 0 0 1 8-8h2a8 8 0 0 1 8 4" />;
const IconBook   = (p) => <Icon {...p}><path d="M4 4h7a3 3 0 0 1 3 3v14a2 2 0 0 0-2-2H4z" /><path d="M20 4h-7a3 3 0 0 0-3 3v14a2 2 0 0 1 2-2h8z" /></Icon>;
const IconClock  = (p) => <Icon {...p}><circle cx="12" cy="12" r="9" /><path d="M12 7v5l3 2" /></Icon>;
const IconPulse  = (p) => <Icon {...p} d="M3 12h4l2-6 4 12 2-6h6" />;
const IconSearch = (p) => <Icon {...p}><circle cx="11" cy="11" r="7" /><path d="m20 20-3.5-3.5" /></Icon>;
const IconSend   = (p) => <Icon {...p} d="M4 12 21 4l-4 17-4-7-9-2z" />;
const IconCopy   = (p) => <Icon {...p}><rect x="9" y="9" width="11" height="11" rx="2" /><path d="M5 15H4a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1h10a1 1 0 0 1 1 1v1" /></Icon>;
const IconBookmark = (p) => <Icon {...p} d="M6 3h12v18l-6-4-6 4z" />;
const IconChevron  = (p) => <Icon {...p} d="m9 6 6 6-6 6" />;
const IconChevronD = (p) => <Icon {...p} d="m6 9 6 6 6-6" />;
const IconPlus     = (p) => <Icon {...p} d="M12 5v14M5 12h14" />;
const IconGrid     = (p) => <Icon {...p}><rect x="3" y="3" width="7" height="7" rx="1" /><rect x="14" y="3" width="7" height="7" rx="1" /><rect x="3" y="14" width="7" height="7" rx="1" /><rect x="14" y="14" width="7" height="7" rx="1" /></Icon>;
const IconList     = (p) => <Icon {...p} d="M8 6h13M8 12h13M8 18h13M3 6h.01M3 12h.01M3 18h.01" />;
const IconFilter   = (p) => <Icon {...p} d="M3 5h18l-7 9v6l-4-2v-4z" />;
const IconClose    = (p) => <Icon {...p} d="M6 6l12 12M6 18 18 6" />;
const IconCheck    = (p) => <Icon {...p} d="m5 12 5 5L20 7" />;
const IconArrowR   = (p) => <Icon {...p} d="M5 12h14m-6-6 6 6-6 6" />;
const IconSparkles = (p) => <Icon {...p}><path d="M12 3v4M12 17v4M3 12h4M17 12h4M6 6l3 3M15 15l3 3M6 18l3-3M15 9l3-3" /></Icon>;
const IconExternal = (p) => <Icon {...p} d="M14 4h6v6M20 4l-9 9M19 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V6a1 1 0 0 1 1-1h5" />;
const IconDot      = ({ size = 8, color = 'currentColor' }) =>
  <svg width={size} height={size} viewBox="0 0 8 8" aria-hidden="true"><circle cx="4" cy="4" r="4" fill={color} /></svg>;

Object.assign(window, {
  IconChat, IconBook, IconClock, IconPulse, IconSearch, IconSend, IconCopy,
  IconBookmark, IconChevron, IconChevronD, IconPlus, IconGrid, IconList,
  IconFilter, IconClose, IconCheck, IconArrowR, IconSparkles, IconExternal,
  IconDot,
});
