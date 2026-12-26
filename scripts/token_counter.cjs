// Offline tokenizer bridge. Install js-tiktoken locally to use this lane.
const {getEncoding} = require("js-tiktoken");
const counter = getEncoding("cl100k_base");
const lines = require("node:readline").createInterface({input:process.stdin});
lines.on("line", line => console.log(counter.encode(JSON.parse(line), [], []).length));
