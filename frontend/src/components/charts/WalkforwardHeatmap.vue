<template>
  <v-chart :option="option" autoresize style="width: 100%; height: 100%" />
</template>

<script setup>
import { computed } from "vue";
import VChart from "vue-echarts";
import { useDashboardStore } from "../../stores/dashboard";
import { emptyOption } from "./emptyOption";

const store = useDashboardStore();

const option = computed(() => {
  if (!store.raw) return {};
  // values are [symbolIndex, foldIndex, test Sharpe] triples.
  const wf = store.raw.walkforward;
  if (!wf || !wf.values?.length)
    return emptyOption("No walk-forward results", "walkforward_report_*.csv");
  const sharpes = wf.values.map((v) => v[2]);
  const min = Math.floor(Math.min(...sharpes) * 2) / 2;
  const max = Math.max(min + 0.5, Math.ceil(Math.max(...sharpes) * 2) / 2);
  return {
    backgroundColor: "transparent",
    animation: false,
    grid: { left: 104, right: 84, top: 28, bottom: 58 },
    tooltip: {
      backgroundColor: "rgba(11,18,32,0.95)",
      borderColor: "#25324F",
      textStyle: { color: "#E8ECF3", fontSize: 17, lineHeight: 22 },
      formatter: (p) => {
        const period = wf.fold_periods?.[p.value[1]];
        return `${wf.symbols[p.value[0]]} / test ${wf.folds[p.value[1]]}<br/>
          ${period ? `Train ${period.train}<br/>Test ${period.test}<br/>` : ""}
          ${wf.strategy} test Sharpe: <b class="mono">${p.value[2].toFixed(2)}</b>`;
      },
    },
    xAxis: {
      type: "category",
      data: wf.symbols,
      splitArea: { show: true },
      axisLabel: { color: "#C7D0E2", fontSize: 16, hideOverlap: true },
      axisLine: { lineStyle: { color: "#25324F" } },
    },
    yAxis: {
      type: "category",
      data: wf.folds,
      name: "Test period",
      nameTextStyle: { color: "#8A96AA", fontSize: 15 },
      splitArea: { show: true },
      axisLabel: { color: "#C7D0E2", fontSize: 15 },
      axisLine: { lineStyle: { color: "#25324F" } },
    },
    visualMap: {
      min,
      max,
      calculable: true,
      orient: "vertical",
      right: 8,
      top: "middle",
      textStyle: { color: "#C7D0E2", fontSize: 15 },
      inRange: { color: ["#1E2B48", "#4E9CFF", "#7DD3FC", "#34D399"] },
    },
    series: [
      {
        name: "Test Sharpe",
        type: "heatmap",
        data: wf.values,
        label: {
          show: true,
          color: "#07101E",
          fontWeight: 700,
          fontSize: 15,
          formatter: (p) => p.value[2].toFixed(2),
        },
        itemStyle: { borderColor: "#0B1220", borderWidth: 1 },
      },
    ],
  };
});
</script>
