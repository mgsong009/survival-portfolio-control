import { defineStore } from "pinia";
import { computed, ref } from "vue";

export const useDashboardStore = defineStore("dashboard", () => {
  const raw = ref(null);
  const loading = ref(true);

  const symbol = ref("Account");
  const startYear = ref(2015);
  const endYear = ref(2025);

  async function load() {
    loading.value = true;
    // Static snapshot written by report/build_dashboard_data.py.
    try {
      const res = await fetch("./dashboard_data.json");
      raw.value = await res.json();
      startYear.value = minYear.value;
      endYear.value = maxYear.value;
    } finally {
      loading.value = false;
      clampYears();
    }
  }

  const minYear = computed(() =>
    raw.value ? Number(raw.value.meta.start.slice(0, 4)) : 2015,
  );
  const maxYear = computed(() =>
    raw.value ? Number(raw.value.meta.end.slice(0, 4)) : 2025,
  );
  const selectedYears = computed(() => endYear.value - startYear.value + 1);
  // Full data range selected: show the official CSV-derived numbers.
  const isFullPeriod = computed(
    () => startYear.value <= minYear.value && endYear.value >= maxYear.value,
  );
  const symbolData = computed(() =>
    raw.value ? raw.value.symbols[symbol.value] : null,
  );
  // Survival states exist per symbol only, not for the equal-weight account.
  const hasStates = computed(() => !!symbolData.value?.series.states);
  const riskBudget = computed(() => raw.value?.meta.risk_budget || {});

  // Keep both years inside the data range, start <= end, and the window at
  // most 11 years. `changed` says which end the user moved, so the other
  // end is the one adjusted.
  function clampYears(changed = "end") {
    startYear.value = Math.max(
      minYear.value,
      Math.min(startYear.value, maxYear.value),
    );
    endYear.value = Math.max(
      minYear.value,
      Math.min(endYear.value, maxYear.value),
    );

    if (startYear.value > endYear.value) {
      if (changed === "start") endYear.value = startYear.value;
      else startYear.value = endYear.value;
    }

    if (selectedYears.value > 11) {
      if (changed === "start")
        endYear.value = Math.min(maxYear.value, startYear.value + 10);
      else startYear.value = Math.max(minYear.value, endYear.value - 10);
    }
  }

  // Index range [i0, i1] of raw.dates covered by the selected years.
  const range = computed(() => {
    if (!raw.value) return { i0: 0, i1: 0 };
    const dates = raw.value.dates;
    let i0 = 0;
    let i1 = dates.length - 1;
    for (let i = 0; i < dates.length; i++) {
      if (Number(dates[i].slice(0, 4)) >= startYear.value) {
        i0 = i;
        break;
      }
    }
    for (let i = dates.length - 1; i >= 0; i--) {
      if (Number(dates[i].slice(0, 4)) <= endYear.value) {
        i1 = i;
        break;
      }
    }
    return { i0, i1 };
  });

  // Series for the selected symbol cut to the year window. Equity and
  // buy & hold are rebased to 1.0 at the window start, and the drawdown
  // is recomputed from the rebased equity.
  const windowed = computed(() => {
    if (!raw.value) return null;
    const { i0, i1 } = range.value;
    const ser = raw.value.symbols[symbol.value].series;
    const dates = raw.value.dates.slice(i0, i1 + 1);
    const eq0 = ser.equity[i0] || 1;
    const bh0 = ser.buyhold[i0] || 1;
    const equity = ser.equity.slice(i0, i1 + 1).map((v) => v / eq0);
    const buyhold = ser.buyhold.slice(i0, i1 + 1).map((v) => v / bh0);
    const states = ser.states ? ser.states.slice(i0, i1 + 1) : null;
    const finalPos = ser.final_position
      ? ser.final_position.slice(i0, i1 + 1)
      : null;
    const alphaPos = ser.alpha_position
      ? ser.alpha_position.slice(i0, i1 + 1)
      : null;

    let peak = equity[0];
    const drawdown = [];
    for (const v of equity) {
      peak = Math.max(peak, v);
      drawdown.push((v - peak) / peak);
    }
    return {
      dates,
      equity,
      buyhold,
      drawdown,
      states,
      finalPos,
      alphaPos,
    };
  });

  // KPI strip: official CSV values for the full period, otherwise
  // recomputed from the sampled (every meta.step_days rows) window curve.
  const kpis = computed(() => {
    if (isFullPeriod.value && symbolData.value?.kpis)
      return symbolData.value.kpis;
    const w = windowed.value;
    return w ? metricsFromCurve(w.equity, w.dates) : null;
  });

  // Share of days (%) in each state: daily full-period values from the
  // builder, or counts of the sampled states for a narrowed window.
  const stateDist = computed(() => {
    if (!hasStates.value) return {};
    if (isFullPeriod.value && symbolData.value.state_dist)
      return symbolData.value.state_dist;
    const w = windowed.value;
    const counts = { Normal: 0, Warning: 0, Defense: 0, Recovery: 0 };
    let total = 0;
    for (const s of w.states) {
      if (s in counts) {
        counts[s]++;
        total++;
      }
    }
    return Object.fromEntries(
      Object.entries(counts).map(([k, v]) => [
        k,
        Number(((v / (total || 1)) * 100).toFixed(2)),
      ]),
    );
  });

  // Metrics for a sampled curve. One sample = meta.step_days trading days,
  // so MaxTUW is in trading days and Worst20d uses a 20-trading-day window
  // like core/metrics.py.
  function metricsFromCurve(curve, dates) {
    if (!curve || !dates || curve.length < 2) return null;
    const n = curve.length;
    const stepDays = raw.value?.meta.step_days || 1;
    const d0 = new Date(dates[0]).getTime();
    const d1 = new Date(dates[n - 1]).getTime();
    const years = Math.max(1 / 365, (d1 - d0) / (365.25 * 24 * 3600 * 1000));
    const cagr = (Math.pow(curve[n - 1] / curve[0], 1 / years) - 1) * 100;
    const rets = [];
    for (let i = 1; i < n; i++) rets.push(curve[i] / curve[i - 1] - 1);
    const mean = rets.reduce((a, b) => a + b, 0) / rets.length;
    const variance =
      rets.reduce((a, b) => a + (b - mean) * (b - mean), 0) / rets.length;
    const stepsPerYear = rets.length / years;
    const vol = Math.sqrt(variance) * Math.sqrt(stepsPerYear) * 100;
    const sharpe = vol > 0 ? (mean * stepsPerYear) / (vol / 100) : 0;
    let peak = curve[0];
    const drawdown = [];
    for (const v of curve) {
      peak = Math.max(peak, v);
      drawdown.push((v - peak) / peak);
    }
    const mdd = Math.min(...drawdown) * 100;
    const windowSteps = Math.max(1, Math.round(20 / stepDays));
    let worst20 = 0;
    for (let i = windowSteps; i < n; i++) {
      worst20 = Math.min(worst20, curve[i] / curve[i - windowSteps] - 1);
    }
    let tuw = 0;
    let cur = 0;
    for (const d of drawdown) {
      if (d < 0) {
        cur += stepDays;
        tuw = Math.max(tuw, cur);
      } else cur = 0;
    }
    return {
      CAGR: Number(cagr.toFixed(2)),
      Vol: Number(vol.toFixed(2)),
      Sharpe: Number(sharpe.toFixed(2)),
      MDD: Number(mdd.toFixed(2)),
      Worst20d: Number((worst20 * 100).toFixed(2)),
      MaxTUW: tuw,
      Calmar: Number((Math.abs(mdd) > 0 ? cagr / Math.abs(mdd) : 0).toFixed(2)),
      FinalEquity: Number((curve[n - 1] / curve[0]).toFixed(4)),
    };
  }

  const strategies = computed(() => {
    if (!symbolData.value) return [];
    const rows = symbolData.value.strategies.map((s) => ({ ...s }));
    const w = windowed.value;
    if (isFullPeriod.value || !w) return rows;
    // Only Buy & Hold and Survival System have daily series, so only those
    // rows are recomputed for a narrowed window; the others keep
    // full-period values.
    const buyHoldMetrics = metricsFromCurve(w.buyhold, w.dates);
    const survivalMetrics = metricsFromCurve(w.equity, w.dates);
    return rows.map((row) => {
      if (row.name === "Buy&Hold" && buyHoldMetrics)
        return { ...row, ...buyHoldMetrics, windowed: true };
      if (row.name === "Survival System" && survivalMetrics)
        return { ...row, ...survivalMetrics, windowed: true };
      return row;
    });
  });

  return {
    raw,
    loading,
    symbol,
    startYear,
    endYear,
    minYear,
    maxYear,
    isFullPeriod,
    symbolData,
    hasStates,
    riskBudget,
    clampYears,
    load,
    windowed,
    kpis,
    stateDist,
    strategies,
  };
});
