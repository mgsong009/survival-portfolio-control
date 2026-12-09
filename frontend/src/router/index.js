import { createRouter, createWebHashHistory } from "vue-router";
import Dashboard from "../views/Dashboard.vue";
import StrategyDetail from "../views/StrategyDetail.vue";
import StateVerification from "../views/StateVerification.vue";
import RobustnessDetail from "../views/RobustnessDetail.vue";
import Methodology from "../views/Methodology.vue";

const routes = [
  { path: "/", name: "dashboard", component: Dashboard },
  { path: "/strategies", name: "strategies", component: StrategyDetail },
  { path: "/states", name: "states", component: StateVerification },
  { path: "/robustness", name: "robustness", component: RobustnessDetail },
  { path: "/methodology", name: "methodology", component: Methodology },
];

export default createRouter({
  history: createWebHashHistory(),
  routes,
});
