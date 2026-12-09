<template>
  <div class="app-shell">
    <header class="topbar">
      <div class="brand">
        <div class="logo"></div>
        <div>
          <div class="title">SURVIVAL SYSTEM</div>
          <div class="subtitle">Survival-State Driven Portfolio Control</div>
        </div>
      </div>
      <nav class="tabs">
        <router-link to="/" class="tab" active-class="active" exact
          >Overview</router-link
        >
        <router-link to="/strategies" class="tab" active-class="active"
          >Strategies</router-link
        >
        <router-link to="/states" class="tab" active-class="active"
          >Survival State</router-link
        >
        <router-link to="/robustness" class="tab" active-class="active"
          >Robustness</router-link
        >
        <router-link to="/methodology" class="tab" active-class="active"
          >Methodology</router-link
        >
      </nav>
      <div class="spacer"></div>
      <div class="meta" v-if="store.raw">
        {{ store.raw.meta.start }} - {{ store.raw.meta.end }} |
        {{ store.raw.meta.n_days }} trading days
      </div>
    </header>
    <main>
      <router-view v-if="!store.loading" />
      <div v-else style="padding: 40px; color: var(--text-3)">
        Loading data...
      </div>
    </main>
  </div>
</template>

<script setup>
import { onMounted } from "vue";
import { useDashboardStore } from "./stores/dashboard";

const store = useDashboardStore();
onMounted(() => store.load());
</script>
