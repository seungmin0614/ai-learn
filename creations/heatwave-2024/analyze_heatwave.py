#!/usr/bin/env python3
"""Korean Peninsula High-SST (28°C+) Observation & Risk Analysis Tool.

Preserves the original NetCDF file and outputs:
  - daily_area.csv       : Daily high-SST area (km^2), ratio (%), mean/max SST
  - region_summary.csv   : Sub-region comparison (West / South / East / Jeju)
  - summary.json         : Structured headline metrics for reuse & comparison
  - heatwave_report.png  : 4-panel visual report
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import netCDF4 as nc
import numpy as np
from datetime import datetime

EARTH_RADIUS_KM = 6371.0

SUB_REGIONS = {
    "서해 (West)": (34.0, 39.0, 122.0, 126.5),
    "남해 (South)": (33.5, 35.5, 126.0, 129.5),
    "제주 주변 (Jeju)": (32.0, 34.0, 125.0, 127.5),
    "동해 (East)": (35.5, 41.0, 128.5, 134.0),
}


def setup_korean_font() -> None:
    plt.rcParams["axes.unicode_minus"] = False
    for font in ("Malgun Gothic", "AppleGothic", "NanumGothic", "DejaVu Sans"):
        if font in {f.name for f in matplotlib.font_manager.fontManager.ttflist}:
            plt.rcParams["font.family"] = font
            break


def cell_areas_km2(lat_vals: np.ndarray, dlat: float, dlon: float) -> np.ndarray:
    """Exact spherical band area (km^2) per latitude row for a regular lat-lon grid."""
    dlon_rad = np.deg2rad(dlon)
    half = dlat / 2.0
    lat_hi = np.deg2rad(np.clip(lat_vals + half, -90.0, 90.0))
    lat_lo = np.deg2rad(np.clip(lat_vals - half, -90.0, 90.0))
    return (EARTH_RADIUS_KM ** 2) * dlon_rad * (np.sin(lat_hi) - np.sin(lat_lo))


def longest_consecutive_run(bool_3d: np.ndarray) -> np.ndarray:
    """Compute longest consecutive True streak along axis=0 for each (lat, lon) cell."""
    n_time, n_lat, n_lon = bool_3d.shape
    current = np.zeros((n_lat, n_lon), dtype=np.int32)
    best = np.zeros((n_lat, n_lon), dtype=np.int32)
    for i in range(n_time):
        frame = bool_3d[i]
        current = np.where(frame, current + 1, 0)
        best = np.maximum(best, current)
    return best


def compute_region_stats(
    hot_bool: np.ndarray,
    sst_filled: np.ndarray,
    ocean_mask: np.ndarray,
    area_grid: np.ndarray,
    lat_sub: np.ndarray,
    lon_sub: np.ndarray,
    bounds: tuple[float, float, float, float],
    cum_days: np.ndarray,
    max_streak: np.ndarray,
) -> dict:
    la0, la1, lo0, lo1 = bounds
    li = (lat_sub >= la0) & (lat_sub <= la1)
    oi = (lon_sub >= lo0) & (lon_sub <= lo1)
    rmask = np.outer(li, oi) & ocean_mask
    if not rmask.any():
        return {}
    total_area = float(area_grid[rmask].sum())
    daily_hot_area = np.array([float(area_grid[hot_bool[i] & rmask].sum()) for i in range(hot_bool.shape[0])])
    peak_i = int(np.argmax(daily_hot_area))
    days_any = int(np.sum(daily_hot_area > 0))
    max_sst = float(np.nanmax(sst_filled[:, rmask]))
    return {
        "ocean_area_km2": round(total_area, 1),
        "days_any_hot": days_any,
        "peak_idx": peak_i,
        "peak_area_km2": round(float(daily_hot_area[peak_i]), 1),
        "peak_area_pct": round(float(daily_hot_area[peak_i] / total_area * 100.0), 1),
        "mean_cum_days": round(float(cum_days[rmask].mean()), 1),
        "max_cum_days": int(cum_days[rmask].max()),
        "max_streak_days": int(max_streak[rmask].max()),
        "max_sst_c": round(max_sst, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze high-SST area and duration around Korea.")
    parser.add_argument(
        "--input",
        default=r"C:\ocean-ai\work\labs\sst.day.mean.2024.nc",
        help="Path to daily mean SST NetCDF file",
    )
    parser.add_argument(
        "--output-dir",
        default=r"C:\ocean-ai\work\creations\heatwave-2024",
        help="Directory to write outputs",
    )
    parser.add_argument("--threshold", type=float, default=28.0, help="High-SST threshold in degC")
    parser.add_argument("--lat-min", type=float, default=28.0)
    parser.add_argument("--lat-max", type=float, default=45.0)
    parser.add_argument("--lon-min", type=float, default=118.0)
    parser.add_argument("--lon-max", type=float, default=142.0)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_korean_font()

    with nc.Dataset(args.input) as ds:
        lat = np.asarray(ds.variables["lat"][:], dtype=np.float64)
        lon = np.asarray(ds.variables["lon"][:], dtype=np.float64)
        time_var = ds.variables["time"]
        raw_dates = nc.num2date(time_var[:], time_var.units)
        dates = [datetime(d.year, d.month, d.day) for d in raw_dates]
        date_strs = [d.strftime("%Y-%m-%d") for d in dates]

        dlat = float(np.median(np.abs(np.diff(lat))))
        dlon = float(np.median(np.abs(np.diff(lon))))

        li = np.where((lat >= args.lat_min) & (lat <= args.lat_max))[0]
        oi = np.where((lon >= args.lon_min) & (lon <= args.lon_max))[0]
        lat_sub = lat[li]
        lon_sub = lon[oi]

        sst_ma = ds.variables["sst"][:, li, :][:, :, oi]
        mask_arr = np.ma.getmaskarray(sst_ma)
        ocean_mask = ~mask_arr.all(axis=0)
        sst_filled = np.where(mask_arr, np.nan, np.asarray(sst_ma, dtype=np.float32))

    year_label = dates[0].strftime("%Y")
    area_1d = cell_areas_km2(lat_sub, dlat, dlon)
    area_grid = np.broadcast_to(area_1d[:, None], (len(lat_sub), len(lon_sub)))
    total_ocean_area = float(area_grid[ocean_mask].sum())

    hot_bool = (~np.isnan(sst_filled)) & (sst_filled >= args.threshold)
    cum_days = hot_bool.sum(axis=0).astype(np.int32)
    max_streak = longest_consecutive_run(hot_bool)

    n_time = sst_filled.shape[0]
    daily_area = np.zeros(n_time, dtype=np.float64)
    daily_mean_sst = np.zeros(n_time, dtype=np.float64)
    daily_max_sst = np.zeros(n_time, dtype=np.float64)

    for i in range(n_time):
        day_hot = hot_bool[i] & ocean_mask
        daily_area[i] = float(area_grid[day_hot].sum())
        frame = sst_filled[i]
        valid = frame[ocean_mask]
        daily_mean_sst[i] = float(np.nanmean(valid))
        daily_max_sst[i] = float(np.nanmax(valid))

    daily_pct = daily_area / total_ocean_area * 100.0
    hot_indices = np.where(daily_area > 0)[0]
    days_any_hot = int(len(hot_indices))
    first_idx = int(hot_indices[0]) if days_any_hot else None
    last_idx = int(hot_indices[-1]) if days_any_hot else None
    peak_idx = int(np.argmax(daily_area))

    # Global max SST in the region
    max_flat = int(np.nanargmax(sst_filled))
    max_ti, max_yi, max_xi = np.unravel_index(max_flat, sst_filled.shape)
    max_sst_val = float(sst_filled[max_ti, max_yi, max_xi])

    # Write daily CSV
    daily_csv = out_dir / f"daily_area_{year_label}.csv"
    with daily_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["date", "hot_area_km2", "hot_area_pct", "mean_sst_c", "max_sst_c"])
        for i in range(n_time):
            writer.writerow([
                date_strs[i],
                f"{daily_area[i]:.1f}",
                f"{daily_pct[i]:.2f}",
                f"{daily_mean_sst[i]:.2f}",
                f"{daily_max_sst[i]:.2f}",
            ])

    # Sub-region comparison
    region_rows = []
    for rname, bounds in SUB_REGIONS.items():
        stats = compute_region_stats(
            hot_bool, sst_filled, ocean_mask, area_grid, lat_sub, lon_sub, bounds, cum_days, max_streak
        )
        if not stats:
            continue
        region_rows.append({
            "region": rname,
            "bounds": bounds,
            "peak_date": date_strs[stats["peak_idx"]],
            **stats,
        })

    region_csv = out_dir / f"region_summary_{year_label}.csv"
    with region_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "region",
            "ocean_area_km2",
            "days_any_hot",
            "peak_date",
            "peak_area_km2",
            "peak_area_pct",
            "mean_cum_days",
            "max_cum_days",
            "max_streak_days",
            "max_sst_c",
        ])
        for r in region_rows:
            writer.writerow([
                r["region"],
                r["ocean_area_km2"],
                r["days_any_hot"],
                r["peak_date"],
                r["peak_area_km2"],
                r["peak_area_pct"],
                r["mean_cum_days"],
                r["max_cum_days"],
                r["max_streak_days"],
                r["max_sst_c"],
            ])

    summary = {
        "input_file": str(args.input),
        "year": year_label,
        "threshold_c": args.threshold,
        "domain": {
            "lat_min": args.lat_min,
            "lat_max": args.lat_max,
            "lon_min": args.lon_min,
            "lon_max": args.lon_max,
        },
        "total_ocean_cells": int(ocean_mask.sum()),
        "total_ocean_area_km2": round(total_ocean_area, 1),
        "days_with_hot_area": days_any_hot,
        "first_hot_date": date_strs[first_idx] if first_idx is not None else None,
        "last_hot_date": date_strs[last_idx] if last_idx is not None else None,
        "peak_date": date_strs[peak_idx],
        "peak_area_km2": round(float(daily_area[peak_idx]), 1),
        "peak_area_pct": round(float(daily_pct[peak_idx]), 2),
        "max_cum_days_cell": int(cum_days[ocean_mask].max()),
        "max_streak_days_cell": int(max_streak[ocean_mask].max()),
        "cells_ge_30_days": int((cum_days[ocean_mask] >= 30).sum()),
        "hottest_sst_c": round(max_sst_val, 2),
        "hottest_date": date_strs[max_ti],
        "hottest_lat": float(lat_sub[max_yi]),
        "hottest_lon": float(lon_sub[max_xi]),
        "sub_regions": [
            {k: v for k, v in r.items() if k not in ("bounds", "peak_idx")}
            for r in region_rows
        ],
    }

    summary_json = out_dir / f"summary_{year_label}.json"
    summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Build 4-panel visual report
    fig = plt.figure(figsize=(14.5, 9.6), dpi=150, facecolor="#f8fafc")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 0.9], hspace=0.33, wspace=0.22,
                          left=0.06, right=0.95, top=0.87, bottom=0.08)

    fig.suptitle(
        f"{year_label}년 한반도 주변 고수온({args.threshold:.0f}°C+) 관측 리포트",
        fontsize=17, fontweight="bold", color="#0f172a", y=0.962,
    )
    subtitle = (
        f"해역: {args.lat_min:.0f}°~{args.lat_max:.0f}°N, {args.lon_min:.0f}°~{args.lon_max:.0f}°E "
        f"(바다 {total_ocean_area/10000:.1f}만 km²)  |  "
        f"관측 기간: {summary['first_hot_date']} ~ {summary['last_hot_date']} ({days_any_hot}일)  |  "
        f"최대: {summary['peak_date']} ({summary['peak_area_km2']/10000:.1f}만 km², {summary['peak_area_pct']:.1f}%)"
    )
    fig.text(0.5, 0.915, subtitle, ha="center", fontsize=10.5, color="#334155")

    lon_grid, lat_grid = np.meshgrid(lon_sub, lat_sub)
    extent = [lon_sub.min(), lon_sub.max(), lat_sub.min(), lat_sub.max()]

    # Panel 1: Cumulative high-SST days
    ax1 = fig.add_subplot(gs[0, 0])
    cum_plot = np.where(ocean_mask, cum_days, np.nan)
    cmap1 = plt.cm.YlOrRd.copy()
    cmap1.set_bad(color="#e2e8f0")
    im1 = ax1.imshow(cum_plot, origin="lower", extent=extent, cmap=cmap1, vmin=0, vmax=max(30, int(cum_days[ocean_mask].max())), aspect="auto")
    cb1 = fig.colorbar(im1, ax=ax1, pad=0.025, fraction=0.046)
    cb1.set_label("누적 일수 (일)", fontsize=9)
    ax1.set_title(f"① 격자별 {args.threshold:.0f}°C 이상 누적 지속 일수", fontsize=11.5, fontweight="bold", pad=8)
    ax1.set_xlabel("경도 (°E)")
    ax1.set_ylabel("위도 (°N)")
    ax1.grid(color="#ffffff", alpha=0.35, linewidth=0.5)

    # Panel 2: Peak day SST + threshold contour
    ax2 = fig.add_subplot(gs[0, 1])
    peak_sst = np.where(ocean_mask, sst_filled[peak_idx], np.nan)
    cmap2 = plt.cm.RdYlBu_r.copy()
    cmap2.set_bad(color="#e2e8f0")
    im2 = ax2.imshow(peak_sst, origin="lower", extent=extent, cmap=cmap2, vmin=18, vmax=32, aspect="auto")
    try:
        cs = ax2.contour(lon_grid, lat_grid, peak_sst, levels=[args.threshold], colors="#0f172a", linewidths=1.5)
        ax2.clabel(cs, fmt=f"{args.threshold:.0f}°C", fontsize=8)
    except Exception:
        pass
    ax2.plot(summary["hottest_lon"], summary["hottest_lat"], marker="*", color="#7f1d1d",
             markersize=10, label=f"연 최고 {summary['hottest_sst_c']:.1f}°C ({summary['hottest_date']})")
    ax2.legend(loc="upper left", fontsize=8, framealpha=0.88)
    cb2 = fig.colorbar(im2, ax=ax2, pad=0.025, fraction=0.046)
    cb2.set_label("표층 수온 (°C)", fontsize=9)
    ax2.set_title(f"② 최대 면적일({summary['peak_date']}) 수온 및 {args.threshold:.0f}°C 등온선", fontsize=11.5, fontweight="bold", pad=8)
    ax2.set_xlabel("경도 (°E)")
    ax2.set_ylabel("위도 (°N)")
    ax2.grid(color="#ffffff", alpha=0.35, linewidth=0.5)

    # Panel 3: Daily high-SST area curve
    ax3 = fig.add_subplot(gs[1, 0])
    area_10k = daily_area / 10000.0
    ax3.fill_between(dates, area_10k, color="#f97316", alpha=0.25)
    ax3.plot(dates, area_10k, color="#ea580c", linewidth=2.0, label=f"{args.threshold:.0f}°C 이상 면적")
    ax3.scatter([dates[peak_idx]], [area_10k[peak_idx]], color="#b91c1c", s=55, zorder=5)
    ax3.annotate(
        f"최대 {summary['peak_date'][5:]}\n{area_10k[peak_idx]:.1f}만 km² ({summary['peak_area_pct']:.1f}%)",
        xy=(dates[peak_idx], area_10k[peak_idx]),
        xytext=(-105, -2),
        textcoords="offset points",
        fontsize=8.5,
        color="#7f1d1d",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#fca5a5", alpha=0.92),
        arrowprops=dict(arrowstyle="->", color="#7f1d1d", lw=1.0),
    )
    if first_idx is not None:
        ax3.axvline(dates[first_idx], color="#64748b", linestyle="--", linewidth=0.9, alpha=0.7)
    if last_idx is not None:
        ax3.axvline(dates[last_idx], color="#64748b", linestyle="--", linewidth=0.9, alpha=0.7)
    ax3.set_title(f"③ 날짜별 {args.threshold:.0f}°C 이상 면적 추이 (만 km²)", fontsize=11.5, fontweight="bold", pad=8)
    ax3.set_ylabel("면적 (만 km²)")
    ax3.xaxis.set_major_locator(mdates.MonthLocator())
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%m월"))
    ax3.set_ylim(bottom=0, top=max(10.0, area_10k.max() * 1.15))
    ax3.grid(axis="y", linestyle=":", alpha=0.6)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    # Panel 4: Sub-region comparison (max consecutive streak & mean cumulative days)
    ax4 = fig.add_subplot(gs[1, 1])
    labels = [r["region"].split(" (")[0] for r in region_rows]
    x = np.arange(len(labels))
    w = 0.36
    mean_cum = [r["mean_cum_days"] for r in region_rows]
    max_str = [r["max_streak_days"] for r in region_rows]
    b1 = ax4.bar(x - w / 2, mean_cum, width=w, color="#fb923c", label="해역 평균 누적 일수")
    b2 = ax4.bar(x + w / 2, max_str, width=w, color="#dc2626", label="최장 연속 지속 일수(지점)")
    ax4.bar_label(b1, fmt="%.1f", padding=2, fontsize=8.5)
    ax4.bar_label(b2, fmt="%d", padding=2, fontsize=8.5)
    ax4.set_xticks(x)
    ax4.set_xticklabels(labels, fontsize=9.5)
    ax4.set_ylabel("일수 (일)")
    ax4.set_title(f"④ 권역별 {args.threshold:.0f}°C 이상 지속 일수 비교", fontsize=11.5, fontweight="bold", pad=8)
    ax4.set_ylim(0, max(max(max_str, default=10), max(mean_cum, default=10)) * 1.25)
    ax4.legend(loc="upper left", fontsize=8.5, framealpha=0.9)
    ax4.grid(axis="y", linestyle=":", alpha=0.6)
    ax4.spines["top"].set_visible(False)
    ax4.spines["right"].set_visible(False)

    # Footer note about scope/limits
    fig.text(
        0.5, 0.018,
        "데이터: NOAA/NCEI OISST v2.1 (0.25°, 일평균 표층 수온)  |  한계: 약 25km 격자 평균이므로 내만 국지 수온·수심별 수온과는 차이가 있음",
        ha="center", fontsize=8.5, color="#64748b",
    )

    report_png = out_dir / f"heatwave_report_{year_label}.png"
    fig.savefig(report_png, dpi=150)
    plt.close(fig)

    print("=== DONE ===")
    print(f"Summary JSON : {summary_json}")
    print(f"Daily CSV    : {daily_csv}")
    print(f"Region CSV   : {region_csv}")
    print(f"Report PNG   : {report_png}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
