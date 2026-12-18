"use strict";
const ClaimScopeReview = (() => {
  const verdicts = new Set(["supports", "contradicts", "partial", "insufficient"]);
  function createSession(claim, candidates, metadata = {}) {
    if (typeof claim !== "string" || !claim.trim() || claim.length > 2000 || !Array.isArray(candidates)) {
      throw new Error("Invalid review input");
    }
    const ids = new Set();
    const evidence = candidates.map((item, index) => {
      if (typeof item.id !== "string" || !item.id || ids.has(item.id) ||
          ![item.title, item.section, item.text].every(value => typeof value === "string") ||
          !Number.isFinite(item.retrieval_score)) throw new Error("Invalid candidate evidence");
      ids.add(item.id);
      return Object.freeze({id:item.id, rank:index+1, title:item.title, section:item.section,
        text:item.text, retrieval_score:item.retrieval_score});
    });
    const labels = new Map();
    return {
      setVerdict(id, verdict) {
        if (!ids.has(id) || !verdicts.has(verdict)) throw new Error("Unknown evidence or review label");
        labels.set(id, verdict);
      },
      count() { return labels.size; },
      export() {
        const corpus = metadata.corpus === "SciFact 2020" ? "SciFact 2020" : "fictional demo corpus";
        const provenance = corpus === "SciFact 2020" ? {corpus_sha256:metadata.corpus_sha256,model_revision:metadata.model_revision} : {};
        return {schema_version:1, corpus, claim:claim.trim(), method:typeof metadata.method === "string" ? metadata.method : "BM25", ...provenance,
          candidates:evidence.map(item => ({...item, verdict:labels.get(item.id) || null}))};
      }
    };
  }

  function download(session) {
    const content = JSON.stringify(session.export(), null, 2);
    const url = URL.createObjectURL(new Blob([content], {type:"application/json"}));
    const link = document.createElement("a");
    link.href = url;
    link.download = "claimscope-review.json";
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  return {createSession, download};
})();
if (typeof module !== "undefined" && module.exports) module.exports = ClaimScopeReview;
