<template>
  <div class="page">
    <div style="display: flex; align-items: center; gap: 10px">
      <router-link to="/" class="back-link">Overview</router-link>
      <h2 style="margin: 0; font-size: 21px">
        Robustness | Walk-Forward, Costs, Ablation, Significance
      </h2>
    </div>
    <ControlBar />

    <div class="detail-grid">
      <div class="card">
        <div class="head">
          <h3>Walk-Forward Test Sharpe (Survival System)</h3>
          <span class="hint" v-if="wf"
            >train {{ wf.train_years }}y / test {{ wf.test_years }}y</span
          >
        </div>
        <div class="chart-wrap"><WalkforwardHeatmap /></div>
      </div>

      <div class="card">
        <div class="head">
          <h3>Cost Sensitivity (Delta CAGR vs Base)</h3>
          <span class="hint">cost_sensitivity_*.csv</span>
        </div>
        <div class="chart-wrap"><CostTornadoChart /></div>
      </div>

      <div class="card">
        <div class="head">
          <h3>Ablation | Survival System Variants</h3>
          <span class="hint">delta vs Full System</span>
        </div>
        <div class="table-wrap">
          <div v-if="!ablationSymbols.length" class="notice">
            No ablation results (ablation_*.csv).
          </div>
          <table v-else class="compact">
            <thead>
              <tr>
                <th>Variant</th>
                <th>CAGR</th>
                <th>Sharpe</th>
                <th>MDD</th>
                <th>Delta Sharpe</th>
                <th>Delta MDD</th>
              </tr>
            </thead>
            <tbody v-for="sym in ablationSymbols" :key="sym">
              <tr v-if="ablationSymbols.length > 1">
                <td colspan="6" class="group">{{ sym }}</td>
              </tr>
              <tr
                v-for="a in ablationRows(sym)"
                :key="sym + a.variant"
                :style="
                  a.variant === BASE_VARIANT
                    ? 'background: rgba(78,156,255,0.07)'
                    : ''
                "
              >
                <td :class="a.variant === BASE_VARIANT ? 'highlight' : ''">
                  {{ a.variant }}
                </td>
                <td>{{ fmt(a.CAGR) }}%</td>
                <td>{{ fmt(a.Sharpe) }}</td>
                <td class="neg">{{ fmt(a.MDD) }}%</td>
                <td :class="cls(delta(sym, a, 'Sharpe'))">
                  {{ fmtDelta(delta(sym, a, "Sharpe")) }}
                </td>
                <td :class="cls(delta(sym, a, 'MDD'))">
                  {{ fmtDelta(delta(sym, a, "MDD"), "%") }}
                </td>
              </tr>
            </tbody>
          </table>

          <table v-if="scoreSymbols.length" class="compact sub">
            <thead>
              <tr>
                <th>Survival Score variant</th>
                <th>Mean</th>
                <th>Min</th>
                <th>Max</th>
              </tr>
            </thead>
            <tbody v-for="sym in scoreSymbols" :key="sym">
              <tr v-if="scoreSymbols.length > 1">
                <td colspan="4" class="group">{{ sym }}</td>
              </tr>
              <tr
                v-for="r in store.raw.survival_score_ablation[sym]"
                :key="sym + r.variant"
              >
                <td>{{ r.variant }}</td>
                <td>{{ fmt(r.mean, 4) }}</td>
                <td>{{ fmt(r.min, 4) }}</td>
                <td>{{ fmt(r.max, 4) }}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <div class="head">
          <h3>Significance &amp; Tuning</h3>
          <span class="hint">significance_*.csv | tuning_*.csv</span>
        </div>
        <div class="table-wrap">
          <div v-if="!sigSymbols.length" class="notice">
            No significance results (significance.enabled is off).
          </div>
          <table v-else class="compact">
            <thead>
              <tr>
                <th>Strategy vs {{ sigBase }}</th>
                <th>Mean diff (bp/day)</th>
                <th>p-value</th>
                <th>p &lt; 0.05</th>
              </tr>
            </thead>
            <tbody v-for="sym in sigSymbols" :key="sym">
              <tr v-if="sigSymbols.length > 1">
                <td colspan="4" class="group">{{ sym }}</td>
              </tr>
              <tr
                v-for="r in store.raw.significance[sym]"
                :key="sym + r.strategy"
              >
                <td>{{ r.strategy }}</td>
                <td :class="cls(r.mean_diff_bps)">
                  {{ fmtDelta(r.mean_diff_bps, "", 3) }}
                </td>
                <td>{{ fmt(r.pvalue, 4) }}</td>
                <td :class="r.pvalue < 0.05 ? 'pos' : ''">
                  {{ r.pvalue == null ? "-" : r.pvalue < 0.05 ? "yes" : "no" }}
                </td>
              </tr>
            </tbody>
          </table>

          <div v-if="!tuning" class="notice" style="margin-top: 10px">
            No tuning results (tuning.enabled is off).
          </div>
          <template v-else>
            <div class="sub-head">
              Optuna tuning | {{ tuning.n_trials }} trials
              <span v-if="tuning.best">
                | best score {{ fmt(tuning.best.score, 4) }}, walk-forward test
                CAGR {{ fmt(tuning.best.cagr_test) }}%, Sharpe
                {{ fmt(tuning.best.sharpe_test) }}, MDD
                {{ fmt(tuning.best.mdd_test) }}%
              </span>
            </div>
            <table class="compact">
              <thead>
                <tr>
                  <th>Parameter</th>
                  <th v-if="tuning.best">Best (applied)</th>
                  <th v-for="t in tuning.top_trials" :key="t.trial">
                    #{{ t.trial }}
                  </th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>Score</td>
                  <td v-if="tuning.best">{{ fmt(tuning.best.score, 4) }}</td>
                  <td v-for="t in tuning.top_trials" :key="t.trial">
                    {{ fmt(t.score, 4) }}
                  </td>
                </tr>
                <tr v-for="p in tuning.param_names" :key="p">
                  <td>{{ p }}</td>
                  <td v-if="tuning.best">
                    {{ fmtParam(tuning.best.params[p]) }}
                  </td>
                  <td v-for="t in tuning.top_trials" :key="t.trial">
                    {{ fmtParam(t.params[p]) }}
                  </td>
                </tr>
              </tbody>
            </table>
          </template>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { computed } from "vue";
import ControlBar from "../components/ControlBar.vue";
import WalkforwardHeatmap from "../components/charts/WalkforwardHeatmap.vue";
import CostTornadoChart from "../components/charts/CostTornadoChart.vue";
import { useDashboardStore } from "../stores/dashboard";

const store = useDashboardStore();
// Variant name written by runtime/diagnostic_runner.run_ablation_study().
const BASE_VARIANT = "Full System";

const wf = computed(() => store.raw?.walkforward || null);
const tuning = computed(() => store.raw?.tuning || null);

// Diagnostics are run per symbol; the account view lists every symbol.
function symbolsOf(table) {
  const all = Object.keys(table || {});
  return all.includes(store.symbol) ? [store.symbol] : all;
}
const ablationSymbols = computed(() => symbolsOf(store.raw?.ablation));
const scoreSymbols = computed(() =>
  symbolsOf(store.raw?.survival_score_ablation),
);
const sigSymbols = computed(() => symbolsOf(store.raw?.significance));
const sigBase = computed(() => {
  const sym = sigSymbols.value[0];
  return store.raw?.significance?.[sym]?.[0]?.compare_to || "base";
});

// Full System first, then the other variants in CSV order.
function ablationRows(sym) {
  const rows = store.raw.ablation[sym] || [];
  return [
    ...rows.filter((r) => r.variant === BASE_VARIANT),
    ...rows.filter((r) => r.variant !== BASE_VARIANT),
  ];
}
function delta(sym, row, key) {
  const base = (store.raw.ablation[sym] || []).find(
    (r) => r.variant === BASE_VARIANT,
  );
  if (!base || row[key] == null || base[key] == null) return null;
  return row[key] - base[key];
}
function fmt(v, digits = 2) {
  if (v === null || v === undefined) return "-";
  return Number(v).toFixed(digits);
}
// Tuning params: integers as-is, floats to 4 decimals.
function fmtParam(v) {
  if (v === null || v === undefined) return "-";
  return Number.isInteger(v) ? String(v) : Number(v).toFixed(4);
}
function fmtDelta(v, unit = "", digits = 2) {
  if (v === null || v === undefined) return "-";
  return (v > 0 ? "+" : "") + v.toFixed(digits) + unit;
}
function cls(v) {
  if (v === null || v === undefined) return "";
  return v >= 0 ? "pos" : "neg";
}
</script>

<style scoped>
.group {
  color: var(--accent);
  font-weight: 700;
}
.sub {
  margin-top: 12px;
}
.sub-head {
  margin: 12px 0 6px 0;
  color: var(--text-2);
  font-size: 15px;
}
</style>
