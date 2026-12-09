<template>
  <div class="page">
    <div style="display: flex; align-items: center; gap: 10px">
      <router-link to="/" class="back-link">Overview</router-link>
      <h2 style="margin: 0; font-size: 21px">Methodology &amp; Formula</h2>
    </div>

    <div class="detail-grid" style="grid-template-columns: 1.2fr 1fr">
      <div class="card">
        <div class="head"><h3>Core Formula</h3></div>
        <div style="padding: 6px 4px 14px 4px">
          <div class="formula" style="font-size: 19px; padding: 16px 18px">
            FinalPosition = AlphaPosition x RiskBudget(SurvivalState)
          </div>

          <h4
            style="
              color: var(--text-2);
              margin: 16px 0 8px 0;
              font-size: 15px;
              text-transform: uppercase;
              letter-spacing: 0.5px;
            "
          >
            Alpha Position
          </h4>
          <ul
            style="
              margin: 0;
              padding-left: 22px;
              color: var(--text-2);
              font-size: 17px;
              line-height: 1.7;
            "
          >
            <li>
              <b style="color: var(--text-1)">Volatility-Breakout</b> signal
              (breakout_k = {{ alpha.breakout_k ?? "-" }})
            </li>
            <li>
              <b style="color: var(--text-1)">Lagged Momentum</b> signal
              (ma_window = {{ alpha.momentum_ma_window ?? "-" }})
            </li>
            <li>
              Combined {{ alpha.breakout_weight ?? "-" }} :
              {{ alpha.momentum_weight ?? "-" }} signal maps AlphaPosition into
              [0, 1]
            </li>
          </ul>

          <h4
            style="
              color: var(--text-2);
              margin: 16px 0 8px 0;
              font-size: 15px;
              text-transform: uppercase;
              letter-spacing: 0.5px;
            "
          >
            Survival State Transition
          </h4>
          <ul
            style="
              margin: 0;
              padding-left: 22px;
              color: var(--text-2);
              font-size: 17px;
              line-height: 1.7;
            "
          >
            <li>
              <b style="color: var(--state-defense)">Defense</b> when drawdown
              or time-under-water crosses the severe threshold
            </li>
            <li>
              <b style="color: var(--state-warning)">Warning</b> when early risk
              pressure appears
            </li>
            <li>
              <b style="color: var(--state-recovery)">Recovery</b> for partial
              re-entry after Defense
            </li>
            <li>
              <b style="color: var(--state-normal)">Normal</b> as the default
              state
            </li>
          </ul>

          <h4
            style="
              color: var(--text-2);
              margin: 16px 0 8px 0;
              font-size: 15px;
              text-transform: uppercase;
              letter-spacing: 0.5px;
            "
          >
            Execution Path
          </h4>
          <div class="formula" style="font-size: 16px">
            runtime.backtest_runner.run_survival_system_sequential()
          </div>
          <div style="margin-top: 10px; font-size: 15px; color: var(--text-3)">
            Parameters shown are the ones used for this snapshot (after tuning,
            if enabled).
          </div>
        </div>
      </div>

      <div class="card">
        <div class="head"><h3>Risk Budget Mapping</h3></div>
        <table class="compact">
          <thead>
            <tr>
              <th>State</th>
              <th style="text-align: right">Risk Budget</th>
              <th>Interpretation</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="row in budgetRows" :key="row.state">
              <td>
                <span class="chip"
                  ><span
                    class="dot"
                    :class="'dot-' + row.state.toLowerCase()"
                  ></span
                  >{{ row.state }}</span
                >
              </td>
              <td style="text-align: right" :class="row.cls">
                {{ row.value ?? "-" }}
              </td>
              <td>{{ row.note }}</td>
            </tr>
          </tbody>
        </table>

        <div class="head" style="margin-top: 18px"><h3>Data Sources</h3></div>
        <table class="compact">
          <tbody>
            <tr>
              <td>Generator</td>
              <td>report/build_dashboard_data.py</td>
            </tr>
            <tr>
              <td>Series, states</td>
              <td>rerun of run_survival_system_sequential()</td>
            </tr>
            <tr>
              <td>KPIs, strategies</td>
              <td>results_{symbol}.csv, account_results.csv</td>
            </tr>
            <tr>
              <td>Walk-forward</td>
              <td>walkforward_report_{symbol}.csv</td>
            </tr>
            <tr>
              <td>Diagnostics</td>
              <td>cost_sensitivity / ablation / significance CSVs</td>
            </tr>
          </tbody>
        </table>

        <div class="head" style="margin-top: 18px">
          <h3>Cost Sensitivity Logic</h3>
        </div>
        <div style="font-size: 16px; color: var(--text-2); line-height: 1.6">
          Each scenario reruns the Survival System with a different fee and
          slippage (run_cost_sensitivity). The tornado chart shows the CAGR
          change against the Base scenario (fee {{ costs.fee_bps ?? "-" }}bp,
          slippage {{ costs.slippage_bps ?? "-" }}bp).
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { computed } from "vue";
import { useDashboardStore } from "../stores/dashboard";

const store = useDashboardStore();
const alpha = computed(() => store.raw?.meta.alpha || {});
const costs = computed(() => store.raw?.meta.costs || {});
const NOTES = {
  Normal: ["Full alpha exposure", "pos"],
  Warning: ["Reduced exposure", ""],
  Defense: ["Strong de-risking", "neg"],
  Recovery: ["Partial re-entry", ""],
};
const budgetRows = computed(() =>
  Object.entries(NOTES).map(([state, [note, cls]]) => ({
    state,
    note,
    cls,
    value: store.riskBudget[state]?.toFixed(2),
  })),
);
</script>
