<template>
  <div class="control-bar">
    <div class="range-group">
      <span class="lbl">Period</span>
      <div class="year-range-wrap">
        <span class="year-pill">{{ store.startYear }}</span>
        <div class="range-slider">
          <div class="track" :style="trackStyle"></div>
          <input
            type="range"
            :min="minYear"
            :max="maxYear"
            step="1"
            v-model.number="store.startYear"
            @input="onStartChange"
          />
          <input
            type="range"
            :min="minYear"
            :max="maxYear"
            step="1"
            v-model.number="store.endYear"
            @input="onEndChange"
          />
        </div>
        <span class="year-pill">{{ store.endYear }}</span>
      </div>
      <span class="lbl" style="margin-left: 8px"
        >({{ store.endYear - store.startYear + 1 }}y)</span
      >
    </div>

    <div class="range-group">
      <span class="lbl">Symbol</span>
      <div class="seg">
        <button
          v-for="s in ['SPY', 'QQQ', 'Account']"
          :key="s"
          :class="{ active: store.symbol === s }"
          @click="store.symbol = s"
        >
          {{ s }}
        </button>
      </div>
    </div>

    <div class="range-group">
      <span class="lbl">Generated</span>
      <span class="mono" style="font-size: 15px; color: var(--text-2)">{{
        generatedAt
      }}</span>
    </div>
  </div>
</template>

<script setup>
import { computed } from "vue";
import { useDashboardStore } from "../stores/dashboard";
const store = useDashboardStore();
// Slider bounds follow the data range.
const minYear = computed(() => store.minYear);
const maxYear = computed(() => store.maxYear);
// When report/build_dashboard_data.py wrote the snapshot.
const generatedAt = computed(() =>
  (store.raw?.meta.generated_at || "-").replace("T", " ").slice(0, 16),
);

// Highlighted segment between the two slider thumbs.
const trackStyle = computed(() => {
  const span = Math.max(1, maxYear.value - minYear.value);
  const a = ((store.startYear - minYear.value) / span) * 100;
  const b = ((store.endYear - minYear.value) / span) * 100;
  return { left: a + "%", width: b - a + "%" };
});

// Two overlaid range inputs: keep start <= end and the window valid.
function onStartChange() {
  store.clampYears("start");
}
function onEndChange() {
  store.clampYears("end");
}
</script>
