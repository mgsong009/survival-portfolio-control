<template>
  <v-chart :option="option" autoresize style="width: 100%; height: 100%" />
</template>

<script setup>
import { computed } from "vue";
import VChart from "vue-echarts";
import { useDashboardStore } from "../../stores/dashboard";
import { emptyOption, NO_ACCOUNT_STATE } from "./emptyOption";

const store = useDashboardStore();
const STATE_COLOR = {
  Normal: "#34D399",
  Warning: "#FBBF24",
  Defense: "#F87171",
  Recovery: "#60A5FA",
};

const option = computed(() => {
  if (store.raw && !store.hasStates) return emptyOption(...NO_ACCOUNT_STATE);
  const w = store.windowed;
  if (!w) return {};

  // One full-height bar per date, coloured by state, drawn as a thin strip.
  const ribbon = w.states.map((state, i) => ({
    value: 1,
    state,
    date: w.dates[i],
    itemStyle: { color: STATE_COLOR[state], opacity: 0.9 },
  }));

  return {
    backgroundColor: "transparent",
    animation: false,
    grid: [
      { left: 82, right: 38, top: 24, height: 30 },
      { left: 82, right: 38, top: 92, bottom: 56 },
    ],
    tooltip: {
      trigger: "axis",
      axisPointer: {
        type: "line",
        lineStyle: { color: "#4E9CFF", type: "dashed" },
      },
      backgroundColor: "rgba(11,18,32,0.96)",
      borderColor: "#25324F",
      textStyle: { color: "#E8ECF3", fontSize: 17, lineHeight: 22 },
      formatter: (params) => {
        // Date index of the hovered point (first param that carries one).
        const idx =
          params.find((p) => Number.isInteger(p.dataIndex))?.dataIndex ?? 0;
        const state = w.states[idx];
        const riskBudget = store.riskBudget[state];
        const alpha = Number(w.alphaPos[idx] ?? 0);
        const finalPosition = Number(w.finalPos[idx] ?? 0);
        const exposureCut = Math.max(0, alpha - finalPosition);

        return `<div style="font-size:16px;color:#C7D0E2;margin-bottom:6px;">${w.dates[idx]}</div>
          <div>Date: <b>${w.dates[idx]}</b></div>
          <div>State: <b style="color:${STATE_COLOR[state]};">${state}</b></div>
          <div>RiskBudget: <b>${riskBudget?.toFixed(2) ?? "-"}</b></div>
          <div>Alpha Position: <b>${alpha.toFixed(2)}</b></div>
          <div>Final Position: <b>${finalPosition.toFixed(2)}</b></div>
          <div>Exposure Cut: <b>${exposureCut.toFixed(2)}</b></div>`;
      },
    },
    legend: {
      top: 60,
      right: 24,
      textStyle: { color: "#C7D0E2", fontSize: 15 },
      icon: "roundRect",
      itemHeight: 9,
      itemWidth: 18,
      itemGap: 12,
    },
    xAxis: [
      {
        type: "category",
        data: w.dates,
        gridIndex: 0,
        boundaryGap: false,
        axisLine: { show: false },
        axisTick: { show: false },
        axisLabel: { show: false },
        splitLine: { show: false },
      },
      {
        type: "category",
        data: w.dates,
        gridIndex: 1,
        boundaryGap: false,
        axisLine: { lineStyle: { color: "#25324F" } },
        axisTick: { show: false },
        axisLabel: {
          color: "#A8B3C7",
          fontSize: 16,
          hideOverlap: true,
          margin: 12,
        },
        splitLine: { show: false },
      },
    ],
    yAxis: [
      {
        type: "value",
        gridIndex: 0,
        min: 0,
        max: 1,
        axisLine: { show: false },
        axisTick: { show: false },
        axisLabel: { show: false },
        splitLine: { show: false },
      },
      {
        type: "value",
        gridIndex: 1,
        min: 0,
        max: 1,
        name: "Position",
        nameTextStyle: { color: "#A8B3C7", fontSize: 16 },
        axisLine: { show: false },
        axisLabel: {
          color: "#C7D0E2",
          fontSize: 16,
          formatter: (v) => v.toFixed(1),
        },
        splitLine: { lineStyle: { color: "#1B2740", type: "dashed" } },
      },
    ],
    series: [
      {
        name: "State Timeline",
        type: "bar",
        xAxisIndex: 0,
        yAxisIndex: 0,
        data: ribbon,
        barWidth: 22,
        silent: true,
        tooltip: { show: false },
      },
      {
        name: "Alpha Position",
        type: "line",
        xAxisIndex: 1,
        yAxisIndex: 1,
        data: w.alphaPos,
        showSymbol: false,
        smooth: true,
        lineStyle: { color: "#E8ECF3", width: 2.1, type: "dashed" },
        z: 3,
      },
      {
        name: "Final Position",
        type: "line",
        xAxisIndex: 1,
        yAxisIndex: 1,
        data: w.finalPos,
        showSymbol: false,
        smooth: true,
        lineStyle: { color: "#4E9CFF", width: 2.8 },
        areaStyle: { color: "rgba(78,156,255,0.12)" },
        z: 4,
      },
    ],
    axisPointer: { link: [{ xAxisIndex: [0, 1] }] },
  };
});
</script>
