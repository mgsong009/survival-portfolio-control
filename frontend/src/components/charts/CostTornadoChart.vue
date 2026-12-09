<template>
  <v-chart
    :key="store.symbol"
    :option="option"
    :update-options="{ notMerge: true }"
    autoresize
    style="width: 100%; height: 100%"
  />
</template>

<script setup>
import { computed } from "vue";
import VChart from "vue-echarts";
import { useDashboardStore } from "../../stores/dashboard";
import { emptyOption } from "./emptyOption";

const store = useDashboardStore();
const SYMBOL_COLOR = ["#4E9CFF", "#A78BFA", "#34D399", "#FBBF24"];

// Symbols to show: the selected one, or every symbol for the account view
// (cost sensitivity is run per symbol only).
const symbols = computed(() => {
  const all = Object.keys(store.raw?.cost_sensitivity || {});
  return all.includes(store.symbol) ? [store.symbol] : all;
});

const option = computed(() => {
  if (!store.raw) return {};
  if (!symbols.value.length)
    return emptyOption("No cost sensitivity results", "cost_sensitivity_*.csv");
  const table = store.raw.cost_sensitivity;
  // Scenario order from the first symbol, minus the Base row (the baseline).
  const scenarios = table[symbols.value[0]]
    .map((r) => r.scenario)
    .filter((s) => s !== "Base");
  const series = symbols.value.map((sym, k) => {
    const rows = table[sym];
    const base = rows.find((r) => r.scenario === "Base");
    return {
      name: sym,
      type: "bar",
      barMaxWidth: 20,
      data: scenarios.map((sc) => {
        const r = rows.find((x) => x.scenario === sc);
        if (!r || !base || r.CAGR == null || base.CAGR == null)
          return { value: null };
        const v = Number((r.CAGR - base.CAGR).toFixed(2));
        return {
          value: v,
          row: r,
          base,
          // Single symbol: colour by sign; several: one colour per symbol.
          itemStyle:
            symbols.value.length > 1
              ? undefined
              : { color: v >= 0 ? "#34D399" : "#F87171" },
        };
      }),
      itemStyle: { color: SYMBOL_COLOR[k % SYMBOL_COLOR.length] },
      label: {
        show: true,
        position: "right",
        color: "#E8ECF3",
        fontSize: 15,
        formatter: (p) =>
          p.value == null
            ? ""
            : (p.value > 0 ? "+" : "") + p.value.toFixed(2) + "%",
      },
    };
  });
  return {
    backgroundColor: "transparent",
    animation: false,
    grid: { left: 104, right: 92, top: 36, bottom: 58 },
    legend: {
      show: symbols.value.length > 1,
      top: 0,
      textStyle: { color: "#C7D0E2", fontSize: 15 },
    },
    tooltip: {
      trigger: "item",
      backgroundColor: "rgba(11,18,32,0.95)",
      borderColor: "#25324F",
      textStyle: { color: "#E8ECF3", fontSize: 17, lineHeight: 22 },
      formatter: (p) => {
        const r = p.data.row;
        const b = p.data.base;
        if (!r) return "";
        return `${p.seriesName} / ${r.scenario}<br/>
          Fee ${r.fee_bps}bp + slippage ${r.slippage_bps}bp<br/>
          Delta CAGR: <b class="mono">${p.value > 0 ? "+" : ""}${p.value}%</b><br/>
          CAGR: <b class="mono">${r.CAGR.toFixed(2)}%</b> (Base ${b.CAGR.toFixed(2)}%)<br/>
          Sharpe: <b class="mono">${r.Sharpe?.toFixed(2) ?? "-"}</b> (Base ${b.Sharpe?.toFixed(2) ?? "-"})`;
      },
    },
    xAxis: {
      type: "value",
      name: "Delta CAGR vs Base (%)",
      nameLocation: "middle",
      nameGap: 32,
      nameTextStyle: { color: "#8A96AA", fontSize: 16 },
      axisLine: { lineStyle: { color: "#25324F" } },
      axisLabel: { color: "#C7D0E2", fontSize: 16 },
      splitLine: { lineStyle: { color: "#1B2740", type: "dashed" } },
    },
    yAxis: {
      type: "category",
      data: scenarios,
      axisLine: { show: false },
      axisLabel: { color: "#C7D0E2", fontSize: 16 },
    },
    series,
  };
});
</script>
