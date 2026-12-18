const input = document.querySelector("#claim-input");
const searchButton = document.querySelector("#search-button");
const errorMessage = document.querySelector("#error-message");
const resultsSection = document.querySelector("#results-section");
const resultsList = document.querySelector("#results-list");
const resultCount = document.querySelector("#result-count");
const exportButton = document.querySelector("#export-review");
const reviewProgress = document.querySelector("#review-progress");
const methodSelect = document.querySelector("#method");
const topK = document.querySelector("#top-k");
let reviewSession = null;
let reviewTotal = 0;
function updateReviewProgress() {
  exportButton.disabled = !reviewSession || reviewTotal === 0;
  reviewProgress.textContent = reviewSession ? reviewSession.count() + " of " + reviewTotal + " reviewed · export includes claim and evidence" : "";
}
exportButton.addEventListener("click", () => { if (reviewSession) ClaimScopeReview.download(reviewSession); });

fetch("/api/config").then(response => response.json()).then(config => {
  const wrap = document.querySelector("#samples");
  for (const sample of config.samples || []) {
    const button = document.createElement("button");
    button.className = "sample";
    button.textContent = "Dev claim " + sample.id;
    button.addEventListener("click", () => {
      if (!searchButton.disabled) { input.value = sample.text; input.focus(); }
    });
    wrap.append(button);
  }
  const summary = document.querySelector("#benchmark-summary");
  summary.replaceChildren();
  const report = config.hosted_benchmark;
  if (report && report.methods) {
    for (const [name, metrics] of Object.entries(report.methods)) {
      const row = document.createElement("div");
      const key = document.createElement("strong");
      key.textContent = name;
      const result = document.createElement("span");
      result.textContent = "Recall@5 " + metrics.recall_at_5.toFixed(3) + " · MRR@5 " + metrics.mrr_at_5.toFixed(3);
      row.append(key, result); summary.append(row);
    }
  } else {
    summary.textContent = "See the repository benchmark report.";
  }
}).catch(() => { document.querySelector("#benchmark-summary").textContent = "Benchmark unavailable. See the repository."; });

function makeVerdictControl(id) {
  const wrap = document.createElement("div");
  wrap.className = "review-control";
  const label = document.createElement("span");
  label.className = "review-label";
  label.textContent = "YOUR REVIEW";
  const choices = document.createElement("div");
  choices.className = "verdict-choices";
  [
    ["Supports", "supports"],
    ["Contradicts", "contradicts"],
    ["Partial", "partial"],
    ["Insufficient", "insufficient"],
  ].forEach(([text, value]) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "verdict-button";
    button.textContent = text;
    button.setAttribute("aria-pressed", "false");
    button.addEventListener("click", () => {
      choices.querySelectorAll("button").forEach((choice) => {
        choice.setAttribute("aria-pressed", "false");
      });
      button.setAttribute("aria-pressed", "true");
      label.textContent = "YOUR REVIEW · " + value.toUpperCase();
      reviewSession.setVerdict(id, value);
      updateReviewProgress();
    });
    choices.append(button);
  });
  wrap.append(label, choices);
  return wrap;
}

function renderCandidate(item, index, maxScore, method) {
  const card = document.createElement("article");
  card.className = "evidence-card";

  const top = document.createElement("div");
  top.className = "card-top";
  const source = document.createElement("div");
  source.className = "source-line";
  const id = document.createElement("span");
  id.className = "doc-id";
  id.textContent = item.id;
  const section = document.createElement("span");
  section.className = "section-tag";
  section.textContent = item.section;
  source.append(id, section);

  const score = document.createElement("div");
  score.className = "score-wrap";
  const scoreText = document.createElement("span");
  scoreText.className = "score-text";
  scoreText.textContent = method + " · " + item.retrieval_score.toFixed(4);
  const bar = document.createElement("span");
  bar.className = "score-track";
  const fill = document.createElement("span");
  fill.className = "score-fill";
  fill.style.width = (maxScore > 0 ? Math.max(3, (item.retrieval_score / maxScore) * 100) : 0) + "%";
  bar.append(fill);
  score.append(scoreText, bar);
  top.append(source, score);

  const title = document.createElement("h3");
  title.textContent = item.title;
  const excerpt = document.createElement("blockquote");
  excerpt.textContent = item.text;
  const meta = document.createElement("p");
  meta.className = "candidate-meta";
  meta.textContent = "SciFact document " + item.id + " · query term coverage " + (item.query_term_coverage * 100).toFixed(0) + "% · ";
  const sourceLink = document.createElement("a");
  sourceLink.href = "https://www.semanticscholar.org/search?q=" + encodeURIComponent(item.title);
  sourceLink.target = "_blank";
  sourceLink.rel = "noopener noreferrer";
  sourceLink.textContent = "Search title on Semantic Scholar";
  meta.append(sourceLink);

  const review = makeVerdictControl(item.id);
  card.style.animationDelay = (index * 55) + "ms";
  card.append(top, title, excerpt, meta, review);
  return card;
}

async function search() {
  if (searchButton.disabled) return;
  const claim = input.value.trim();
  errorMessage.hidden = true;
  if (!claim) {
    errorMessage.textContent = "Add a claim first.";
    errorMessage.hidden = false;
    input.focus();
    return;
  }
  searchButton.disabled = true;
  input.disabled = true; methodSelect.disabled = true; topK.disabled = true;
  searchButton.querySelector("span:first-child").textContent = "Searching…";
  resultsSection.hidden = true;
  try {
    const response = await fetch("/api/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ claim, method: methodSelect.value, top_k: Number(topK.value) }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Search failed.");
    resultsList.replaceChildren();
    const candidates = data.candidates || [];
    reviewSession = ClaimScopeReview.createSession(claim, candidates, {corpus:data.corpus, method:data.method, corpus_sha256:data.corpus_sha256, model_revision:data.model_revision});
    reviewTotal = candidates.length;
    updateReviewProgress();
    resultCount.textContent = candidates.length + " documents · " + data.elapsed_ms + " ms";
    if (candidates.length === 0) {
      const empty = document.createElement("div");
      empty.className = "empty-state";
      empty.textContent = "No matching document returned. This does not establish the absence of evidence.";
      resultsList.append(empty);
    } else {
      const maxScore = Math.max(...candidates.map((candidate) => candidate.retrieval_score));
      candidates.forEach((candidate, index) => {
        resultsList.append(renderCandidate(candidate, index, maxScore, data.method));
      });
    }
    resultsSection.hidden = false;
    resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (error) {
    errorMessage.textContent = error.message || "Could not connect to the live service. Try again or use the browser fallback.";
    errorMessage.hidden = false;
  } finally {
    searchButton.disabled = false;
    input.disabled = false; methodSelect.disabled = false; topK.disabled = false;
    searchButton.querySelector("span:first-child").textContent = "Find evidence";
  }
}

searchButton.addEventListener("click", search);
input.addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter") search();
});
