<template>
  <div class="kpi-strip" v-if="kpi">
    <div class="kpi" :class="kpi.CAGR >= 0 ? 'pos' : 'neg'">
      <div class="label">CAGR</div>
      <div class="value">{{ fmtPct(kpi.CAGR) }}</div>
      <div class="delta">
        {{
          store.isFullPeriod
            ? "official"
            : `window, ${store.raw.meta.step_days}d-sampled`
        }}
        |
        {{ store.symbol }}
      </div>
    </div>
    <div class="kpi">
      <div class="label">Sharpe</div>
      <div
        class="value"
        :style="{
          color: kpi.Sharpe > 1.5 ? 'var(--positive)' : 'var(--text-1)',
        }"
      >
        {{ fmtNum(kpi.Sharpe) }}
      </div>
      <div class="delta">Vol {{ fmtPct(kpi.Vol) }}</div>
    </div>
    <div class="kpi neg">
      <div class="label">Max Drawdown</div>
      <div class="value">{{ fmtPct(kpi.MDD) }}</div>
      <div class="delta">peak-to-trough</div>
    </div>
    <div class="kpi neg">
      <div class="label">Worst 20d</div>
      <div class="value">{{ fmtPct(kpi.Worst20d) }}</div>
      <div class="delta">rolling window</div>
    </div>
    <div class="kpi">
      <div class="label">Max TUW</div>
      <div class="value">
        {{ kpi.MaxTUW ?? "-"
        }}<span style="font-size: 16px; color: var(--text-3)">d</span>
      </div>
      <div class="delta">trading days under water</div>
    </div>
    <div class="kpi pos">
      <div class="label">Final Equity</div>
      <div class="value">{{ fmtNum(kpi.FinalEquity) }}x</div>
      <div class="delta">
        {{ store.isFullPeriod ? "vs initial capital" : "vs start of window" }}
      </div>
    </div>
  </div>
</template>

<script setup>
import { computed } from "vue";
import { useDashboardStore } from "../stores/dashboard";

const store = useDashboardStore();
const kpi = computed(() => store.kpis);

function fmtPct(v) {
  if (v === null || v === undefined) return "-";
  return (v > 0 ? "+" : "") + v.toFixed(2) + "%";
}
function fmtNum(v) {
  return v === null || v === undefined ? "-" : v.toFixed(2);
}
</script>
