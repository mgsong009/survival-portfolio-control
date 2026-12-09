// Placeholder chart option shown when the data has no source for a view.
export function emptyOption(text, subtext = "") {
  return {
    backgroundColor: "transparent",
    title: {
      text,
      subtext,
      left: "center",
      top: "middle",
      textStyle: { color: "#C7D0E2", fontSize: 17, fontWeight: 600 },
      subtextStyle: { color: "#8A96AA", fontSize: 15 },
    },
  };
}

export const NO_ACCOUNT_STATE = [
  "No account-level survival state",
  "States are classified per symbol: select SPY or QQQ",
];
