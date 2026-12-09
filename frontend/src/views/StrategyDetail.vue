<template>
  <div class="page">
    <div style="display: flex; align-items: center; gap: 10px">
      <router-link to="/" class="back-link">← Overview</router-link>
      <h2 style="margin: 0; font-size: 21px">
        Strategy Comparison / Selected Symbol Strategies
      </h2>
    </div>
    <ControlBar />

    <div class="detail-grid">
      <div class="card">
        <div class="head">
          <h3>Risk-Return Map (Sharpe vs MDD, size=CAGR)</h3>
        </div>
        <div class="chart-wrap"><StrategyScatterChart /></div>
      </div>

      <div class="card">
        <div class="head"><h3>Equity vs Buy & Hold (current window)</h3></div>
        <div class="chart-wrap"><EquityDrawdownChart /></div>
      </div>

      <div class="card span-2x">
        <div class="head">
          <h3>Performance Table</h3>
          <span class="hint">{{
            store.isFullPeriod
              ? "full period | results CSV"
              : "* recomputed for the window from sampled curves; other rows are full-period"
          }}</span>
        </div>
        <div style="overflow: auto">
          <table class="compact">
            <thead>
              <tr>
                <th>Strategy</th>
                <th style="text-align: right">CAGR</th>
                <th style="text-align: right">Sharpe</th>
                <th style="text-align: right">MDD</th>
                <th style="text-align: right">Worst 20d</th>
                <th style="text-align: right">Risk-adj Rank</th>
              </tr>
            </thead>
            <tbody>
              <tr
                v-for="(s, i) in ranked"
                :key="s.name"
                :style="
                  s.name === 'Survival System'
                    ? 'background: rgba(78,156,255,0.07)'
                    : ''
                "
              >
                <td :class="s.name === 'Survival System' ? 'highlight' : ''">
                  {{ s.name }}{{ s.windowed ? " *" : "" }}
                </td>
                <td
                  style="text-align: right"
                  :class="s.CAGR >= 10 ? 'pos' : ''"
                >
                  {{ fmt(s.CAGR) }}%
                </td>
                <td
                  style="text-align: right"
                  :class="s.Sharpe >= 1.5 ? 'pos' : ''"
                >
                  {{ fmt(s.Sharpe) }}
                </td>
                <td style="text-align: right" class="neg">{{ fmt(s.MDD) }}%</td>
                <td style="text-align: right" class="neg">
                  {{ fmt(s.Worst20d) }}%
                </td>
                <td style="text-align: right">#{{ i + 1 }}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { computed } from "vue";
import ControlBar from "../components/ControlBar.vue";
import EquityDrawdownChart from "../components/charts/EquityDrawdownChart.vue";
import StrategyScatterChart from "../components/charts/StrategyScatterChart.vue";
import { useDashboardStore } from "../stores/dashboard";

const store = useDashboardStore();
const ranked = computed(() => {
  if (!store.raw) return [];
  return [...store.strategies].sort(
    (a, b) => (b.Sharpe ?? -Infinity) - (a.Sharpe ?? -Infinity),
  );
});
function fmt(v) {
  return v === null || v === undefined ? "-" : v.toFixed(2);
}
</script>
