// Runs the page's app.js against a stand-in document: asks one question before
// anything has loaded, presses the buttons it is given, prints what shows each time.
const fs = require("fs");
const path = require("path");
const vm = require("vm");

const {question, presses, replies} = JSON.parse(process.argv[2]);
const root = path.join(__dirname, "..");
replies["/eval/report.json"] = [[200, JSON.parse(fs.readFileSync(path.join(root, "eval/report.json")))]];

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
const held = {};
for (const url of ["/status", "/eval/report.json"]) {
  held[url] = new Promise(resolve => { arrive[url] = resolve; });
}

vm.runInNewContext(fs.readFileSync(path.join(root, "src/taxcite/web/app.js"), "utf8"), {
  document: {getElementById: $},
  fetch: async url => {
    requested.push(url);
    await held[url];
    const [status, body] = replies[url].length > 1 ? replies[url].shift() : replies[url][0];
    if (!status) throw new TypeError("Failed to fetch");
    return {ok: status < 400, status, json: async () => body};
  },
});

const settle = () => new Promise(resolve => setTimeout(resolve, 20));

const look = () => ({
  asked: requested.includes("/ask"),
  mode: $("ansmode").textContent,
  why: $("answhy").textContent,
  cites: $("anscites").innerHTML,
  note: $("gatenote").textContent,
  buttons: ["approve", "decline"].every(id =>
    $("review").innerHTML.includes(`id="${id}"`) && !$(id).disabled),
});

const press = async button => {
  if (button === "ask") $("askform").submit({preventDefault() {}});
  else if (look().buttons) $(button).click();
  else throw new Error(`there is no ${button} button to press`);
  await settle();
};

(async () => {
  $("q").value = question;
  await press("ask");
  arrive["/status"]();
  await settle();
  arrive["/eval/report.json"]();
  await settle();
  const shown = [look()];
  for (const button of presses) {
    await press(button);
    shown.push(look());
  }
  console.log(JSON.stringify(shown));
})();
