<template>
  <div class="page">
    <ControlBar />
    <KpiStrip />

    <div class="grid grid-main">
      <div class="card span-2y clickable" @click="$router.push('/strategies')">
        <div class="head">
          <h3>Equity Curve & Underwater Drawdown</h3>
          <div class="legend-row">
            <span class="chip"
              ><span class="dot" style="background: #4e9cff"></span>Survival
              System</span
            >
            <span class="chip"
              ><span class="dot" style="background: #6b7891"></span>Buy &
              Hold</span
            >
            <span class="chip"
              ><span class="dot" style="background: #f87171"></span
              >Drawdown</span
            >
            <span class="hint">details</span>
          </div>
        </div>
        <div class="chart-wrap"><EquityDrawdownChart /></div>
      </div>

      <div class="card clickable" @click="$router.push('/states')">
        <div class="head">
          <h3>Survival State Distribution</h3>
          <span class="hint">verify</span>
        </div>
        <div class="chart-wrap"><StateDonutChart /></div>
      </div>

      <div class="card clickable" @click="$router.push('/robustness')">
        <div class="head">
          <h3>Walk-Forward Sharpe Stability</h3>
          <span class="hint">{{ wfHint }} | robustness</span>
        </div>
        <div class="chart-wrap"><WalkforwardHeatmap /></div>
      </div>

      <div class="card clickable" @click="$router.push('/strategies')">
        <div class="head">
          <h3>Strategy Risk-Return (Sharpe vs MDD)</h3>
          <span class="hint">strategy set / selected symbol</span>
        </div>
        <div class="chart-wrap"><StrategyScatterChart /></div>
      </div>

      <div class="card clickable" @click="$router.push('/robustness')">
        <div class="head">
          <h3>Cost Sensitivity (Delta CAGR vs Base)</h3>
          <span class="hint">fee/slippage scenarios | robustness</span>
        </div>
        <div class="chart-wrap"><CostTornadoChart /></div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { computed } from "vue";
import ControlBar from "../components/ControlBar.vue";
import KpiStrip from "../components/KpiStrip.vue";
import EquityDrawdownChart from "../components/charts/EquityDrawdownChart.vue";
import StateDonutChart from "../components/charts/StateDonutChart.vue";
import StrategyScatterChart from "../components/charts/StrategyScatterChart.vue";
import WalkforwardHeatmap from "../components/charts/WalkforwardHeatmap.vue";
import CostTornadoChart from "../components/charts/CostTornadoChart.vue";
import { useDashboardStore } from "../stores/dashboard";

const store = useDashboardStore();
const wfHint = computed(() => {
  const n = store.raw?.walkforward?.folds?.length || 0;
  return `${n} test folds`;
});
</script>
