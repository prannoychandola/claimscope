"use strict";

const ClaimScopeRetrieval = (() => {
  const stopwords = new Set("a an and are as at be been by for from in is it of on or that the to was were with this these those than into under using use used we our their they which while".split(" "));
  function tokenize(text) {
    if (typeof text !== "string") throw new TypeError("Query text must be a string");
    return (text.toLowerCase().match(/[a-z0-9]+/g) || []).filter(term => !stopwords.has(term));
  }
  function createBM25(documents) {
    if (!Array.isArray(documents) || !documents.length) throw new Error("At least one document is required");
    const ids = new Set(), df = new Map();
    const indexed = documents.map(doc => {
      const id = String(doc.id ?? "").trim();
      if (!id || ids.has(id)) throw new Error("Document IDs must be non-empty and unique");
      ids.add(id);
      if (![doc.title, doc.section, doc.text].every(value => typeof value === "string")) {
        throw new TypeError("Document text must be a string");
      }
      const tokens = tokenize([doc.title, doc.section, doc.text].join(" "));
      const freq = new Map();
      for (const token of tokens) freq.set(token, (freq.get(token) || 0) + 1);
      for (const token of freq.keys()) df.set(token, (df.get(token) || 0) + 1);
      return {doc: {...doc, id}, freq, length: tokens.length};
    });
    const avg = indexed.reduce((sum, item) => sum + item.length, 0) / indexed.length || 1;
    return (query, topK = 5) => {
      if (!Number.isSafeInteger(topK) || topK < 1) throw new Error("top_k must be a positive integer");
      const terms = tokenize(query);
      if (!terms.length) return [];
      const unique = new Set(terms), n = indexed.length, k1 = 1.5, b = 0.75;
      return indexed.map(({doc, freq, length}) => {
        let score = 0;
        for (const term of terms) {
          const tf = freq.get(term) || 0;
          if (!tf) continue;
          const idf = Math.log(1 + (n - df.get(term) + 0.5) / (df.get(term) + 0.5));
          score += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * length / avg));
        }
        return {doc, score, coverage: [...unique].filter(term => freq.has(term)).length / unique.size};
      }).filter(item => item.score > 0)
        .sort((a, b) => b.score - a.score || (a.doc.id < b.doc.id ? -1 : a.doc.id > b.doc.id ? 1 : 0))
        .slice(0, Math.min(topK, 100))
        .map(({doc, score, coverage}) => ({...doc, retrieval_score: Number(score.toFixed(4)), query_term_coverage: Number(coverage.toFixed(4))}));
    };
  }
  return {createBM25, tokenize};
})();

if (typeof module !== "undefined" && module.exports) module.exports = ClaimScopeRetrieval;
