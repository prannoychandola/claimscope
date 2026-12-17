const input=document.querySelector("#claim-input");
const searchButton=document.querySelector("#search-button");
const errorMessage=document.querySelector("#error-message");
const resultsSection=document.querySelector("#results-section");
const resultsList=document.querySelector("#results-list");
const resultCount=document.querySelector("#result-count");
const exportButton = document.querySelector("#export-review");
const reviewProgress = document.querySelector("#review-progress");
let reviewSession = null;
let reviewTotal = 0;
function updateReviewProgress() {
  exportButton.disabled = !reviewSession || reviewTotal === 0;
  reviewProgress.textContent = reviewSession ? reviewSession.count() + " of " + reviewTotal + " reviewed · export includes claim and evidence" : "";
}
exportButton.addEventListener("click", () => { if (reviewSession) ClaimScopeReview.download(reviewSession); });
let rank = null;
async function loadCorpus() {
  if (rank) return;
  const response = await fetch("data/demo_corpus.json");
  if (!response.ok) throw new Error("Demo passages could not be loaded.");
  const data = await response.json();
  rank = ClaimScopeRetrieval.createBM25(data.documents);
}
function makeVerdictControl(id){const wrap=document.createElement("div");wrap.className="review-control";const label=document.createElement("span");label.className="review-label";label.textContent="YOUR REVIEW";const choices=document.createElement("div");choices.className="verdict-choices";[["Supports","supports"],["Contradicts","contradicts"],["Partial","partial"],["Insufficient","insufficient"]].forEach(([text,value])=>{const button=document.createElement("button");button.type="button";button.className="verdict-button";button.textContent=text;button.setAttribute("aria-pressed","false");button.addEventListener("click",()=>{choices.querySelectorAll("button").forEach(choice=>choice.setAttribute("aria-pressed","false"));button.setAttribute("aria-pressed","true");label.textContent="YOUR REVIEW · "+value.toUpperCase();reviewSession.setVerdict(id,value);updateReviewProgress()});choices.append(button)});wrap.append(label,choices);return wrap}
function renderCandidate(item,index,maxScore){const card=document.createElement("article");card.className="evidence-card";const top=document.createElement("div");top.className="card-top";const source=document.createElement("div");source.className="source-line";const id=document.createElement("span");id.className="doc-id";id.textContent=item.id;const section=document.createElement("span");section.className="section-tag";section.textContent=item.section;source.append(id,section);const score=document.createElement("div");score.className="score-wrap";const scoreText=document.createElement("span");scoreText.className="score-text";scoreText.textContent="BM25 "+item.retrieval_score.toFixed(2);const track=document.createElement("span");track.className="score-track";const fill=document.createElement("span");fill.className="score-fill";fill.style.width=(maxScore?Math.max(3,item.retrieval_score/maxScore*100):0)+"%";track.append(fill);score.append(scoreText,track);top.append(source,score);const title=document.createElement("h3");title.textContent=item.title;const excerpt=document.createElement("blockquote");excerpt.textContent=item.text;const meta=document.createElement("p");meta.className="candidate-meta";meta.textContent="Fictional demo passage · query term coverage "+(item.query_term_coverage*100).toFixed(0)+"%";card.style.animationDelay=index*45+"ms";card.append(top,title,excerpt,meta,makeVerdictControl(item.id));return card}
function search(){const claim=input.value.trim();errorMessage.hidden=true;if(!claim){errorMessage.textContent="Add a claim first.";errorMessage.hidden=false;input.focus();return}const candidates=rank(claim);reviewSession=ClaimScopeReview.createSession(claim,candidates);reviewTotal=candidates.length;updateReviewProgress();resultsList.replaceChildren();resultCount.textContent=candidates.length+" passages";if(!candidates.length){const empty=document.createElement("div");empty.className="empty-state";empty.textContent="No useful lexical match found in the small demo corpus. That does not establish that no evidence exists.";resultsList.append(empty)}else{const maxScore=Math.max(...candidates.map(c=>c.retrieval_score));candidates.forEach((candidate,index)=>resultsList.append(renderCandidate(candidate,index,maxScore)))}resultsSection.hidden=false;resultsSection.scrollIntoView({behavior:"smooth",block:"start"})}
document.querySelectorAll("[data-sample]").forEach(button=>button.addEventListener("click",()=>{if(searchButton.disabled)return;input.value=button.dataset.sample;input.focus()}));
searchButton.addEventListener("click",()=>{searchButton.disabled=true;input.disabled=true;searchButton.querySelector("span").textContent="Searching…";loadCorpus().then(search).catch(error=>{errorMessage.textContent=error.message;errorMessage.hidden=false}).finally(()=>{searchButton.disabled=false;input.disabled=false;searchButton.querySelector("span").textContent="Find passages"})});
input.addEventListener("keydown",event=>{if((event.ctrlKey||event.metaKey)&&event.key==="Enter")searchButton.click()});
