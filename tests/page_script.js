// Runs the page's app.js against a stand-in document: asks one question before
// anything has loaded, approves it if it stops for review, prints what shows.
const fs = require("fs");
const path = require("path");
const vm = require("vm");

const replies = JSON.parse(process.argv[2]);
const root = path.join(__dirname, "..");
replies["/eval/report.json"] = JSON.parse(fs.readFileSync(path.join(root, "eval/report.json")));

const element = () => ({
  children: [], dataset: {}, style: {}, value: "", placeholder: "", innerHTML: "", textContent: "",
  classList: {add() {}, remove() {}, toggle() {}},
  setAttribute() {},
  querySelectorAll: () => [],
  addEventListener(type, run) { this[type] = run; },
});
const elements = {};
const $ = id => elements[id] ??= element();
const requested = [];
const arrive = {};

vm.runInNewContext(fs.readFileSync(path.join(root, "src/taxcite/web/app.js"), "utf8"), {
  document: {getElementById: $},
  fetch: async url => {
    requested.push(url);
    if (!url.startsWith("/ask")) await new Promise(resolve => { arrive[url] = resolve; });
    return {ok: replies[url] !== null, json: async () => replies[url]};
  },
});

const settle = () => new Promise(resolve => setTimeout(resolve, 20));

(async () => {
  $("q").value = replies.question;
  $("askform").submit({preventDefault() {}});
  await settle();
  arrive["/status"]();
  await settle();
  arrive["/eval/report.json"]();
  await settle();
  const shown = {asked: requested.includes("/ask"), mode: $("ansmode").textContent, why: $("answhy").textContent};
  if ($("approve").click) {
    $("approve").click();
    await settle();
  }
  shown.cites = $("anscites").innerHTML;
  console.log(JSON.stringify(shown));
})();
