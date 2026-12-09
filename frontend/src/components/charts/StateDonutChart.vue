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
  const dist = store.stateDist;
  if (!dist || Object.keys(dist).length === 0) return {};
  const data = Object.entries(dist).map(([k, v]) => ({
    value: v,
    name: k,
    itemStyle: { color: STATE_COLOR[k] },
  }));
  return {
    backgroundColor: "transparent",
    animation: false,
    tooltip: {
      trigger: "item",
      backgroundColor: "rgba(11,18,32,0.95)",
      borderColor: "#25324F",
      textStyle: { color: "#E8ECF3", fontSize: 17, lineHeight: 22 },
      formatter: (p) => {
        const rb = store.riskBudget[p.name];
        return `<b style="color:${p.color};">${p.name}</b><br/>
                Share: <b class="mono">${p.value.toFixed(2)}%</b><br/>
                Risk Budget: <b class="mono">${rb?.toFixed(2) ?? "-"}</b>`;
      },
    },
    legend: {
      bottom: 4,
      textStyle: { color: "#C7D0E2", fontSize: 15 },
      icon: "roundRect",
      itemHeight: 10,
      itemWidth: 18,
    },
    series: [
      {
        name: "State Distribution",
        type: "pie",
        radius: ["49%", "70%"],
        center: ["50%", "44%"],
        avoidLabelOverlap: true,
        label: {
          show: true,
          color: "#E8ECF3",
          fontSize: 16,
          lineHeight: 18,
          width: 104,
          overflow: "truncate",
          formatter: (p) => `${p.name}\n${p.value.toFixed(1)}%`,
        },
        labelLine: { length: 14, length2: 10, lineStyle: { color: "#8A96AA" } },
        labelLayout: { hideOverlap: true },
        data,
      },
    ],
  };
});
</script>
