"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {execFileSync} = require("node:child_process");
const {createBM25} = require("../web/retrieval.js");
const root = path.resolve(__dirname, "..");
const documents = JSON.parse(fs.readFileSync(path.join(root, "data/demo_corpus.json"), "utf8").replace(/^\uFEFF/, "")).documents;
const rank = createBM25(documents);

test("browser and Python BM25 match rankings and rounded scores on the same corpus", () => {
  const queries = ["hybrid retrieval evidence recall", "retrieval retrieval", "the and", "no-match-xyzabc", "model evidence", "ABC 123", "explainable medical", ...documents.map(doc => doc.title)];
  const python = "import json,sys; from app import rank_evidence; print(json.dumps([rank_evidence(q, 5) for q in json.loads(sys.argv[1])]))";
  const expected = JSON.parse(execFileSync(process.env.PYTHON || "python", ["-c", python, JSON.stringify(queries)], {cwd: root, encoding:"utf8"}));
  for (const [i, query] of queries.entries()) assert.deepEqual(rank(query), expected[i], query);
});

test("browser ranking rejects invalid inputs and sorts ties deterministically", () => {
  assert.throws(() => rank("the", false), /positive integer/);
  assert.throws(() => rank("the", 0), /positive integer/);
  assert.throws(() => createBM25([documents[0], documents[0]]), /unique/);
  const tie = createBM25([{id:"b", title:"same", section:"", text:"word"}, {id:"A", title:"same", section:"", text:"word"}]);
  assert.deepEqual(tie("word").map(doc => doc.id), ["A", "b"]);
});
test("manual review export ties labels to exact candidate snapshots", () => {
  const {createSession} = require("../web/review.js");
  const candidates = rank(documents[0].title);
  const session = createSession("fixture claim", candidates);
  session.setVerdict(candidates[0].id,"partial");
  assert.equal(session.count(),1);
  assert.equal(session.export().candidates[0].verdict,"partial");
  assert.equal(session.export().candidates[0].text,candidates[0].text);
  assert.throws(() => session.setVerdict("unknown","supports"), /Unknown/);
  assert.throws(() => session.setVerdict(candidates[0].id,"invalid"), /Unknown/);
  const next = createSession("new claim", candidates);
  assert.equal(next.count(),0);
});
