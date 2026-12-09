<template>
  <v-chart :option="option" autoresize style="width: 100%; height: 100%" />
</template>

<script setup>
import { computed } from "vue";
import VChart from "vue-echarts";
import { useDashboardStore } from "../../stores/dashboard";

const store = useDashboardStore();

const option = computed(() => {
  const w = store.windowed;
  if (!w) return {};
  return {
    backgroundColor: "transparent",
    animation: false,
    grid: [
      { left: 76, right: 34, top: 18, height: "56%" },
      { left: 76, right: 34, top: "73%", height: "21%" },
    ],
    tooltip: {
      trigger: "axis",
      axisPointer: {
        type: "cross",
        lineStyle: { color: "#4E9CFF", type: "dashed" },
      },
      backgroundColor: "rgba(11,18,32,0.95)",
      borderColor: "#25324F",
      textStyle: { color: "#E8ECF3", fontSize: 17, lineHeight: 22 },
      formatter: (params) => {
        const date = params[0].axisValueLabel;
        let html = `<div style="font-size:16px;color:#A8B3C7;margin-bottom:6px;">${date}</div>`;
        params.forEach((p) => {
          const v = typeof p.value === "number" ? p.value : p.value[1];
          html += `<div style="display:flex;justify-content:space-between;gap:14px;">
            <span><span style="display:inline-block;width:8px;height:8px;border-radius:50%;background:${p.color};margin-right:6px;"></span>${p.seriesName}</span>
            <b style="font-family:monospace;">${typeof v === "number" ? v.toFixed(3) : v}</b></div>`;
        });
        return html;
      },
    },
    legend: { show: false },
    xAxis: [
      {
        type: "category",
        data: w.dates,
        gridIndex: 0,
        axisLine: { lineStyle: { color: "#25324F" } },
        axisLabel: { color: "#8A96AA", fontSize: 16, hideOverlap: true },
        splitLine: { show: false },
        boundaryGap: false,
      },
      {
        type: "category",
        data: w.dates,
        gridIndex: 1,
        axisLine: { lineStyle: { color: "#25324F" } },
        axisLabel: { color: "#8A96AA", fontSize: 16, hideOverlap: true },
        splitLine: { show: false },
        boundaryGap: false,
      },
    ],
    yAxis: [
      {
        type: "value",
        gridIndex: 0,
        name: "Equity (x)",
        nameTextStyle: { color: "#8A96AA", fontSize: 16 },
        axisLine: { show: false },
        axisLabel: {
          color: "#C7D0E2",
          fontSize: 16,
          formatter: (v) => v.toFixed(1) + "x",
        },
        splitLine: { lineStyle: { color: "#1B2740", type: "dashed" } },
      },
      {
        type: "value",
        gridIndex: 1,
        name: "Drawdown",
        nameTextStyle: { color: "#8A96AA", fontSize: 16 },
        max: 0,
        axisLine: { show: false },
        axisLabel: {
          color: "#C7D0E2",
          fontSize: 16,
          formatter: (v) => (v * 100).toFixed(1) + "%",
        },
        splitLine: { lineStyle: { color: "#1B2740", type: "dashed" } },
      },
    ],
    series: [
      {
        name: "Survival System",
        type: "line",
        xAxisIndex: 0,
        yAxisIndex: 0,
        data: w.equity,
        showSymbol: false,
        smooth: false,
        lineStyle: { width: 2, color: "#4E9CFF" },
        areaStyle: {
          color: {
            type: "linear",
            x: 0,
            y: 0,
            x2: 0,
            y2: 1,
            colorStops: [
              { offset: 0, color: "rgba(78,156,255,0.32)" },
              { offset: 1, color: "rgba(78,156,255,0)" },
            ],
          },
        },
        z: 3,
      },
      {
        name: "Buy & Hold",
        type: "line",
        xAxisIndex: 0,
        yAxisIndex: 0,
        data: w.buyhold,
        showSymbol: false,
        lineStyle: { width: 1.4, color: "#6B7891", type: "dashed" },
        z: 2,
      },
      {
        name: "Drawdown",
        type: "line",
        xAxisIndex: 1,
        yAxisIndex: 1,
        data: w.drawdown,
        showSymbol: false,
        lineStyle: { width: 1, color: "#F87171" },
        areaStyle: { color: "rgba(248,113,113,0.25)" },
      },
    ],
    axisPointer: { link: [{ xAxisIndex: "all" }] },
  };
});
</script>
