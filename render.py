
from __future__ import annotations

import curses
import time
from typing import Optional

from .panel import GRID, Panel


def safe_addstr(win: curses.window, y: int, x: int, s: str, attr: int = 0) -> None:
    h, w = win.getmaxyx()
    if y < 0 or y >= h or x >= w:
        return
    max_len = max(0, w - x - 1)
    if max_len <= 0:
        return
    try:
        win.addstr(y, x, s[:max_len], attr)
    except curses.error:
        pass


def draw_box(stdscr: curses.window, y: int, x: int, h: int, w: int, title: str, attr: int = 0) -> None:
    if h < 3 or w < 4:
        return
    try:
        stdscr.attron(attr)
        stdscr.addch(y, x, curses.ACS_ULCORNER)
        stdscr.addch(y, x + w - 1, curses.ACS_URCORNER)
        stdscr.addch(y + h - 1, x, curses.ACS_LLCORNER)
        stdscr.addch(y + h - 1, x + w - 1, curses.ACS_LRCORNER)
        for xx in range(x + 1, x + w - 1):
            stdscr.addch(y, xx, curses.ACS_HLINE)
            stdscr.addch(y + h - 1, xx, curses.ACS_HLINE)
        for yy in range(y + 1, y + h - 1):
            stdscr.addch(yy, x, curses.ACS_VLINE)
            stdscr.addch(yy, x + w - 1, curses.ACS_VLINE)
        stdscr.attroff(attr)
    except curses.error:
        pass
    safe_addstr(stdscr, y, x + 2, f' {title} ', attr | curses.A_BOLD)


def draw_panel(stdscr: curses.window, top: int, left: int, panel: Optional[Panel], title: str = '', attr: int = 0, masked: bool = False) -> None:
    if title:
        safe_addstr(stdscr, top - 1, left, title, attr | curses.A_BOLD)
    scan_y = int((time.time() * 6) % GRID)
    if panel is None and masked:
        for y in range(GRID):
            safe_addstr(stdscr, top + y, left, ('··' if y == scan_y else '??') * GRID, attr | (curses.A_BOLD if y != scan_y else 0))
        return
    if panel is None:
        return
    for y in range(panel.size):
        row = []
        for x in range(panel.size):
            filled = panel.get(x, y)
            cell = '██' if filled else '  '
            if y == scan_y:
                cell = '▓▓' if filled else '··'
            row.append(cell)
        safe_addstr(stdscr, top + y, left, ''.join(row), attr)


def progress_bar(value: float, width: int = 18) -> str:
    value = max(0.0, min(1.0, value))
    filled = int(round(value * width))
    return '█' * filled + '·' * (width - filled)
