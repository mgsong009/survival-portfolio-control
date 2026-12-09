<template>
  <div class="page">
    <div class="page-title">
      <router-link to="/" class="back-link">Overview</router-link>
      <h2>Survival State Verification</h2>
      <span class="title-note"
        >State classification controls RiskBudget and compresses final
        exposure.</span
      >
    </div>
    <ControlBar />

    <div class="detail-grid">
      <div class="card">
        <div class="head">
          <h3>Position Compression Timeline</h3>
          <div class="legend-row">
            <span v-for="st in states" :key="st" class="chip"
              ><span class="dot" :class="'dot-' + st.toLowerCase()"></span
              >{{ st }} RB {{ fmtRb(st) }}</span
            >
          </div>
        </div>
        <p class="takeaway">
          The thin state timeline above the position lines shows how RiskBudget
          compresses Alpha Position into Final Position.
        </p>
        <div class="chart-wrap"><StateRibbonChart /></div>
      </div>

      <div class="card">
        <div class="head"><h3>State Distribution (current window)</h3></div>
        <div class="chart-wrap"><StateDonutChart /></div>
      </div>

      <div class="card span-2x">
        <div class="head">
          <h3>State-wise Statistics</h3>
          <span class="hint"
            >daily states from run_survival_system_sequential()</span
          >
        </div>
        <div v-if="!store.hasStates" class="notice">
          The account is an equal-weight mix of per-symbol returns and has no
          survival state of its own. Select SPY or QQQ.
        </div>
        <div v-else class="table-wrap">
          <table class="compact">
            <thead>
              <tr>
                <th>State</th>
                <th>Risk Budget</th>
                <th>Share (window)</th>
                <th>Share (full period, daily)</th>
                <th>Avg Daily Net Return (bp, full period)</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="s in states" :key="s">
                <td>
                  <span class="chip"
                    ><span class="dot" :class="'dot-' + s.toLowerCase()"></span
                    >{{ s }}</span
                  >
                </td>
                <td>{{ fmtRb(s) }}</td>
                <td class="highlight">
                  {{ (store.stateDist[s] || 0).toFixed(2) }}%
                </td>
                <td>{{ fmt(store.symbolData.state_dist?.[s]) }}%</td>
                <td :class="avgBps(s) >= 0 ? 'pos' : 'neg'">
                  {{ fmt(avgBps(s)) }} bp
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
import ControlBar from "../components/ControlBar.vue";
import StateRibbonChart from "../components/charts/StateRibbonChart.vue";
import StateDonutChart from "../components/charts/StateDonutChart.vue";
import { useDashboardStore } from "../stores/dashboard";

const store = useDashboardStore();
const states = ["Normal", "Warning", "Defense", "Recovery"];

function fmt(v) {
  return v === null || v === undefined ? "-" : v.toFixed(2);
}
function fmtRb(s) {
  return fmt(store.riskBudget[s]);
}
// Mean Survival System daily net return on days in this state.
function avgBps(s) {
  return store.symbolData?.state_avg_return_bps?.[s] ?? null;
}
</script>
