/* How many labelled images are the simulated ones worth? The learning curve of scripts/plot_learning_curve.py. */
import { lineChart } from "./chart.js?v=0e323163ae";

const host = document.getElementById("labelsChart");
const seg = document.getElementById("labelsRule");
const data = await fetch("demo/data/few_labels.json").then((r) => r.json());
const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;
const ARMS = [["real", "real images alone", "#ffffff"], ["with_simulated", "with 216 simulated images", "var(--ours)"]];

const spec = (score) => ({
  label: "Dice score of the liver segmentation on real test images over the number of labelled real images. The curve with simulated images starts higher, and the difference becomes smaller with more labelled images.",
  x: { log: true, from: 3.6, to: 88, ticks: data.numbers.map((n) => [n, String(n)]), title: "labelled real images" },
  y: { from: 0.05, to: 0.7, ticks: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6].map((v) => [v, v.toFixed(1)]) },
  start: 4,
  lines: ARMS.map(([key, name, color]) => ({ name, color, points: data.scores[score].map((r) => [r.n_real, mean(r[key]), Math.min(...r[key]), Math.max(...r[key])]) })),
  flat: [{ name: "one fixed mask for every image", color: "rgb(255 255 255 / 0.42)", y: data.floor.dice_pos }],
});
const draw = lineChart(host, spec("dice_last"));
seg.onclick = ({ target }) => {
  const button = target.closest("button");
  if (!button) return;
  for (const b of seg.children) b.classList.toggle("is-on", b === button);
  draw(spec(button.dataset.score));
};
