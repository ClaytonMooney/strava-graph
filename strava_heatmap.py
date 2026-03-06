"""
Clayton's Strava Run Log - GitHub-style Activity Heatmap
Fetches running activities from Strava and renders a contribution-style heatmap.

Usage:
    python strava_heatmap.py

Requirements:
    pip install httpx matplotlib numpy
"""

import httpx
import json
import os
from datetime import date, timedelta
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch


# ── CONFIG ──────────────────────────────────────────────────────────────────
CLIENT_ID     = "141884"
CLIENT_SECRET = "77acb5375d5e521c9224ac498a8174dc2e4fb5ef"
REFRESH_TOKEN = "de14565a5918020762df970d3ca65b87269934f9"
OUTPUT_PNG    = "/home/user/files/images/strava_heatmap.png"
CACHE_JSON    = "/home/user/files/tmp/strava_runs.json"


# ── AUTH ─────────────────────────────────────────────────────────────────────
def get_access_token():
    resp = httpx.post("https://www.strava.com/oauth/token", data={
        "client_id":     CLIENT_ID,
        "client_secret": CLIENT_SECRET,
        "refresh_token": REFRESH_TOKEN,
        "grant_type":    "refresh_token",
    })
    resp.raise_for_status()
    return resp.json()["access_token"]


# ── FETCH ACTIVITIES ──────────────────────────────────────────────────────────
def fetch_runs(access_token):
    headers = {"Authorization": f"Bearer {access_token}"}
    all_runs, page = [], 1
    while True:
        resp = httpx.get(
            "https://www.strava.com/api/v3/athlete/activities",
            headers=headers,
            params={"per_page": 200, "page": page},
            timeout=30,
        )
        data = resp.json()
        if not data:
            break
        all_runs.extend(a for a in data if a.get("sport_type") == "Run")
        if len(data) < 200:
            break
        page += 1
    return all_runs


# ── AGGREGATE BY DAY ─────────────────────────────────────────────────────────
def aggregate_by_day(runs, since: str = "2026-01-01"):
    """Returns {date: total_km} for each day with a run on or after `since`."""
    daily = defaultdict(float)
    for run in runs:
        day = run["start_date_local"][:10]   # "YYYY-MM-DD"
        if day < since:
            continue
        daily[day] += run["distance"] / 1000  # metres → km
    return daily


# ── BUILD HEATMAP ─────────────────────────────────────────────────────────────
def build_heatmap(daily_km: dict, since: str = "2026-01-01"):
    # ── date window: from `since` through end of current week ──
    today     = date.today()
    # end on the Saturday of the current week
    days_to_sat = (5 - today.weekday()) % 7   # Mon=0, Sat=5
    end_date  = today + timedelta(days=days_to_sat)

    # Fixed start: January 1 2026 exactly — no snapping back into 2025
    start_date = date.fromisoformat(since)

    total_days = (end_date - start_date).days + 1
    total_weeks = (total_days + 6) // 7

    # Grid: rows = day-of-week (0=Sun … 6=Sat), cols = week index
    grid = np.full((7, total_weeks), np.nan)

    cur = start_date
    while cur <= end_date:
        col = (cur - start_date).days // 7
        row = cur.weekday()          # Mon=0..Sun=6
        row = (row + 1) % 7          # shift so Sun=0, Mon=1 … Sat=6
        key = cur.strftime("%Y-%m-%d")
        if key in daily_km:
            grid[row, col] = daily_km[key]
        else:
            grid[row, col] = 0.0     # rest day (not nan)
        cur += timedelta(days=1)

    # Mask future days
    today_col = (today - start_date).days // 7
    today_row = (today.weekday() + 1) % 7
    for c in range(total_weeks):
        for r in range(7):
            if c > today_col or (c == today_col and r > today_row):
                grid[r, c] = np.nan

    return grid, start_date, total_weeks


# ── PLOT ──────────────────────────────────────────────────────────────────────
def plot_heatmap(grid, start_date, total_weeks, daily_km):
    # ── colour map ──
    # rest = very light grey, then #9be9a8 → #40c463 → #30a14e → #216e39
    rest_color   = "#ebedf0"
    github_greens = ["#9be9a8", "#40c463", "#30a14e", "#216e39"]
    cmap = LinearSegmentedColormap.from_list(
        "strava_green",
        [rest_color] + github_greens,
        N=256,
    )

    # ── figure ──
    CELL   = 13      # px per cell
    GAP    = 2       # gap between cells
    step   = CELL + GAP
    fig_w  = total_weeks * step / 72 + 2.2
    fig_h  = 7       * step / 72 + 2.8

    fig = plt.figure(figsize=(fig_w, fig_h), facecolor="#0d1117")
    ax  = fig.add_axes([0.10, 0.22, 0.88, 0.62])
    ax.set_facecolor("#0d1117")

    # ── max distance for colour scaling ──
    valid = grid[~np.isnan(grid)]
    max_km = np.percentile(valid[valid > 0], 97) if (valid > 0).any() else 30

    # ── draw cells ──
    day_labels = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]
    for r in range(7):
        for c in range(total_weeks):
            val = grid[r, c]
            if np.isnan(val):
                color = "#161b22"   # future / out-of-range
            elif val == 0:
                color = "#161b22"   # rest day
            else:
                norm = min(val / max_km, 1.0)
                color = cmap(0.08 + norm * 0.92)
            rect = FancyBboxPatch(
                (c * step, (6 - r) * step),
                CELL, CELL,
                boxstyle="round,pad=1",
                linewidth=0,
                facecolor=color,
            )
            ax.add_patch(rect)

    # ── axes limits ──
    ax.set_xlim(-2, total_weeks * step + 2)
    ax.set_ylim(-2, 7 * step + 2)
    ax.set_aspect("equal")
    ax.axis("off")

    # ── day-of-week labels (left) ──
    show_days = {1: "Mon", 3: "Wed", 5: "Fri"}
    for r, label in show_days.items():
        ax.text(
            -6, (6 - r) * step + CELL / 2,
            label,
            ha="right", va="center",
            fontsize=8, color="#8b949e",
            fontfamily="monospace",
        )

    # ── month labels (top) ──
    prev_month = None
    for c in range(total_weeks):
        week_start = start_date + timedelta(weeks=c)
        # Only label months that are >= 2026-01-01
        if week_start >= start_date and week_start.month != prev_month:
            ax.text(
                c * step + CELL / 2,
                7 * step + 4,
                week_start.strftime("%b '%y"),
                ha="left", va="bottom",
                fontsize=8, color="#8b949e",
                fontfamily="monospace",
            )
            prev_month = week_start.month

    # ── title ──
    fig.text(
        0.10, 0.92,
        "Clayton's Run Log",
        ha="left", va="bottom",
        fontsize=16, fontweight="bold",
        color="#e6edf3", fontfamily="sans-serif",
    )

    # ── stats subtitle ──
    total_runs = sum(1 for v in daily_km.values() if v > 0)
    total_km   = sum(daily_km.values())
    fig.text(
        0.10, 0.87,
        f"{total_runs} runs  ·  {total_km:,.0f} km total  ·  2026 YTD",
        ha="left", va="bottom",
        fontsize=9, color="#8b949e", fontfamily="monospace",
    )

    # ── legend ──
    legend_x  = 0.10
    legend_y  = 0.07
    box_size  = 0.018
    spacing   = 0.025
    labels    = ["0", f"{max_km*0.25:.0f}k", f"{max_km*0.5:.0f}k",
                 f"{max_km*0.75:.0f}k", f"{max_km:.0f}k+"]
    norms     = [0, 0.25, 0.5, 0.75, 1.0]

    fig.text(legend_x - 0.005, legend_y + box_size / 2,
             "Less", ha="right", va="center",
             fontsize=8, color="#8b949e", fontfamily="monospace")

    for i, (norm, lbl) in enumerate(zip(norms, labels)):
        if norm == 0:
            col = "#161b22"
        else:
            col = cmap(0.08 + norm * 0.92)
        rect = plt.Rectangle(
            (legend_x + i * spacing, legend_y),
            box_size, box_size,
            transform=fig.transFigure,
            clip_on=False,
            facecolor=col,
            edgecolor="none",
            linewidth=0,
        )
        # rounded via a different approach
        fig.patches.append(rect)

    fig.text(legend_x + len(norms) * spacing + 0.005,
             legend_y + box_size / 2,
             "More", ha="left", va="center",
             fontsize=8, color="#8b949e", fontfamily="monospace")

    # distance tick labels under legend boxes
    for i, lbl in enumerate(labels):
        fig.text(
            legend_x + i * spacing + box_size / 2,
            legend_y - 0.012,
            lbl,
            ha="center", va="top",
            fontsize=6.5, color="#8b949e", fontfamily="monospace",
        )

    fig.text(
        legend_x + (len(norms) - 1) * spacing / 2 + box_size / 2,
        legend_y - 0.025,
        "km / day",
        ha="center", va="top",
        fontsize=7, color="#6e7681", fontfamily="monospace",
    )

    return fig


# ── MAIN ──────────────────────────────────────────────────────────────────────
def main():
    # Load cached runs if available, else fetch
    if os.path.exists(CACHE_JSON):
        print("Loading runs from cache...")
        with open(CACHE_JSON) as f:
            runs = json.load(f)
    else:
        print("Fetching access token...")
        token = get_access_token()
        print("Fetching runs from Strava...")
        runs = fetch_runs(token)
        with open(CACHE_JSON, "w") as f:
            json.dump(runs, f)

    print(f"Total runs: {len(runs)}")

    daily_km   = aggregate_by_day(runs, since="2026-01-01")
    grid, start_date, total_weeks = build_heatmap(daily_km, since="2026-01-01")

    fig = plot_heatmap(grid, start_date, total_weeks, daily_km)

    os.makedirs(os.path.dirname(OUTPUT_PNG), exist_ok=True)
    fig.savefig(OUTPUT_PNG, dpi=200, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    print(f"Saved: {OUTPUT_PNG}")
    plt.close(fig)


if __name__ == "__main__":
    main()
