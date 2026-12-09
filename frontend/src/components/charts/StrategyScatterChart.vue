<template>
  <v-chart
    :key="chartKey"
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

const store = useDashboardStore();
// Remount the chart when inputs change so labels are laid out from scratch.
const chartKey = computed(
  () => `${store.symbol}-${store.startYear}-${store.endYear}`,
);

// Short point labels; full names appear on hover.
const LABELS = {
  "Buy & Hold": "B&H",
  "Buy&Hold": "B&H",
  "Trend Filter": "Trend",
  "Vol Target": "VolT",
  CPPI: "CPPI",
  "Trailing Stop": "Stop",
  "Fixed Rebalance": "Rebal",
  "Alpha only": "Alpha",
  "DD Rule": "DD Rule",
  "Survival System": "Survival",
};

const LABEL_POSITIONS = {
  "Buy & Hold": "bottom",
  "Buy&Hold": "bottom",
  "Trend Filter": "left",
  "Vol Target": "top",
  CPPI: "right",
  "Trailing Stop": "bottom",
  "Fixed Rebalance": "left",
  "Alpha only": "top",
  "DD Rule": "left",
  "Survival System": "right",
};

const option = computed(() => {
  if (!store.raw) return {};
  const data = store.strategies.map((s) => ({
    name: s.name,
    value: [s.MDD, s.Sharpe, s.CAGR],
    labelName: LABELS[s.name] || s.name,
    label: { position: LABEL_POSITIONS[s.name] || "right" },
    itemStyle: {
      color: s.name === "Survival System" ? "#4E9CFF" : "#A8B3C7",
      borderColor:
        s.name === "Survival System" ? "#7DD3FC" : "rgba(232,236,243,0.18)",
      borderWidth: s.name === "Survival System" ? 2 : 1,
    },
  }));
  // Axis bounds: MDD rounded out to multiples of 5 (capped at 0), Sharpe
  // rounded up to the next 0.5 with some headroom for labels.
  const mdds = data.map((d) => d.value[0]);
  const sharpes = data.map((d) => d.value[1]);
  const minMdd = Math.floor((Math.min(...mdds, -1) - 1.5) / 5) * 5;
  const maxMdd = Math.min(0, Math.ceil((Math.max(...mdds, 0) + 1.5) / 5) * 5);
  const maxSharpe = Math.max(...sharpes, 1);
  const yMax = Math.ceil((maxSharpe + 0.45) * 2) / 2;

  return {
    backgroundColor: "transparent",
    animation: false,
    grid: { left: 82, right: 96, top: 68, bottom: 64, containLabel: true },
    tooltip: {
      trigger: "item",
      backgroundColor: "rgba(11,18,32,0.95)",
      borderColor: "#25324F",
      textStyle: { color: "#E8ECF3", fontSize: 16 },
      formatter: (p) =>
        `<b>${p.data.name}</b><br/>Sharpe: <b>${p.data.value[1].toFixed(2)}</b><br/>MDD: <b>${p.data.value[0].toFixed(2)}%</b><br/>CAGR: <b>${p.data.value[2].toFixed(2)}%</b>`,
    },
    xAxis: {
      type: "value",
      name: "Max Drawdown (%)",
      min: minMdd,
      max: maxMdd,
      nameTextStyle: { color: "#8A96AA", fontSize: 15 },
      nameLocation: "middle",
      nameGap: 38,
      axisLine: { lineStyle: { color: "#25324F" } },
      axisLabel: { color: "#C7D0E2", fontSize: 15, formatter: (v) => `${v}%` },
      splitLine: { lineStyle: { color: "#1B2740", type: "dashed" } },
    },
    yAxis: {
      type: "value",
      name: "Sharpe",
      max: yMax,
      nameTextStyle: { color: "#8A96AA", fontSize: 15 },
      axisLine: { show: false },
      axisLabel: { color: "#C7D0E2", fontSize: 15 },
      splitLine: { lineStyle: { color: "#1B2740", type: "dashed" } },
    },
    series: [
      {
        type: "scatter",
        data,
        clip: false,
        symbolSize: (val) =>
          Math.max(14, Math.min(30, Math.abs(val[2]) * 1.35)),
        label: {
          show: true,
          distance: 9,
          color: "#E8ECF3",
          fontSize: 13,
          fontWeight: 700,
          backgroundColor: "rgba(11,18,32,0.78)",
          borderColor: "rgba(139,152,174,0.26)",
          borderWidth: 1,
          borderRadius: 4,
          padding: [3, 5],
          formatter: (p) => p.data.labelName,
        },
        labelLayout: {
          hideOverlap: true,
          moveOverlap: "shiftY",
        },
        emphasis: {
          label: {
            show: true,
            formatter: (p) => p.data.name,
          },
        },
      },
    ],
  };
});
</script>
