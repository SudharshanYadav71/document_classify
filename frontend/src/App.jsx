import { useState, useCallback, useRef } from "react";

const SAMPLES = {
  news: `The Federal Reserve announced a 25 basis point interest rate hike Wednesday, its tenth consecutive increase aimed at curbing inflation that has persisted above the 2% target. Fed Chair Jerome Powell stated officials remain committed to restoring price stability, though he acknowledged the labor market has shown signs of cooling. Several economists warn further tightening could tip the economy into recession by mid-2024.`,
  legal: `WHEREAS, the Licensor hereby grants to Licensee a non-exclusive, non-transferable, revocable license to use the Software solely for Licensee's internal business purposes; WHEREAS, Licensee agrees to indemnify, defend, and hold harmless Licensor from any claims, damages, losses, costs arising out of Licensee's breach of this Agreement.`,
  code: `def classify_document(text, vectorizer, model):\n    cleaned = preprocess(text)\n    tokens = tokenize(cleaned)\n    tfidf_vec = vectorizer.transform([" ".join(tokens)])\n    proba = model.predict_proba(tfidf_vec)[0]\n    top_idx = np.argsort(proba)[::-1][:3]\n    return {"category": model.classes_[top_idx[0]], "confidence": float(proba[top_idx[0]])}`,
  medical: `The patient, a 54-year-old male with type 2 diabetes and hypertension, presented to emergency with acute onset chest pain radiating to the left arm, diaphoresis, and shortness of breath. ECG revealed ST-segment elevation consistent with inferior myocardial infarction. Troponin I was elevated at 4.8 ng/mL. The patient was administered aspirin 325 mg and heparin before emergent cardiac catheterization.`,
  email: `Hi Sarah, just following up on the Q3 budget review from Tuesday's meeting. Could you share the updated forecast spreadsheet before EOD Friday? The finance team needs it for the board presentation Monday. Please loop in Marcus on any changes to the marketing allocation — he flagged a discrepancy in the last version.`,
  research: `This study investigates the relationship between sleep deprivation and cognitive performance using a randomized controlled trial (n=240). Participants were assigned to sleep restriction (4 hrs/night) or control (8 hrs/night) over 14 days. Repeated-measures ANOVA revealed significant effects on all cognitive measures (p<0.001), with the sleep-restricted group showing 28% slower reaction times.`,
};

const CAT_COLORS = {
  "News / Journalism": "#f59e0b", "Legal Document": "#a78bfa", "Source Code": "#34d399",
  "Medical / Clinical": "#f87171", "Business Email": "#60a5fa", "Academic / Research": "#22d3ee",
  "Financial Report": "#fb923c", "Marketing / Sales": "#f472b6", "Technical Documentation": "#2dd4bf",
  "Government / Policy": "#94a3b8", "Scientific Report": "#818cf8", "Personal / Informal": "#a3e635",
};

const PIPELINE = ["Input", "Preprocess", "Embed", "Classify", "Output"];

export default function App() {
  const [text, setText] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [activeStage, setActiveStage] = useState(-1);
  const [doneStage, setDoneStage] = useState(-1);
  const [history, setHistory] = useState([]);
  const [dragOver, setDragOver] = useState(false);
  const fileRef = useRef();

  const animatePipeline = async () => {
    for (let i = 0; i < PIPELINE.length; i++) {
      setActiveStage(i);
      setDoneStage(i - 1);
      await new Promise((r) => setTimeout(r, 350));
    }
    setActiveStage(-1); setDoneStage(4);
    setTimeout(() => setDoneStage(-1), 400);
  };

  const classify = useCallback(async () => {
    const t = text.trim();
    if (!t) return;
    setLoading(true); setError(""); setResult(null);
    animatePipeline();
    try {
      const res = await fetch("http://localhost:8000/classify", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: t }),
      });
      if (!res.ok) throw new Error(`Server error ${res.status}`);
      const d = await res.json();
      setResult(d);
      setHistory((h) => [{ text: t.slice(0, 60) + "…", result: d }, ...h].slice(0, 5));
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }, [text]);

  const handleDrop = (e) => {
    e.preventDefault(); setDragOver(false);
    const file = e.dataTransfer.files[0]; if (!file) return;
    const r = new FileReader(); r.onload = (ev) => setText(ev.target.result); r.readAsText(file);
  };

  const cc = result ? (result.confidence >= 0.3 ? "#cbf14a" : result.confidence >= 0.15 ? "#f59e0b" : "#f87171") : "#aaa";
  const tier = result ? (result.confidence >= 0.3 ? "HIGH CONFIDENCE" : result.confidence >= 0.15 ? "MEDIUM CONFIDENCE" : "LOW CONFIDENCE") : "";
  const top6 = result ? Object.entries(result.scores).sort((a, b) => b[1] - a[1]).slice(0, 6) : [];

  return (
    <div style={{ background: "#111", minHeight: "100vh", color: "#e8e8e8", fontFamily: "'IBM Plex Mono', monospace" }}>
      {/* Google Fonts */}
      <link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@300;400;500;600&display=swap" rel="stylesheet" />

      {/* Header */}
      <header style={{ padding: "28px 32px 24px", borderBottom: "1px solid #222" }}>
        {/* removed external badge */}
        <div style={{ fontSize: 11, letterSpacing: ".12em", color: "#555", marginBottom: 8 }}>INTERNSHIP PROJECT · NLP / ML</div>
        <div style={{ fontSize: 38, fontWeight: 600 }}>Doc<span style={{ color: "#cbf14a" }}>Classify</span></div>
      </header>

      {/* Pipeline */}
      <div style={{ display: "flex", borderBottom: "1px solid #222" }}>
        {PIPELINE.map((s, i) => (
          <div key={s} style={{ flex: 1, padding: "14px 20px", borderRight: i < 4 ? "1px solid #222" : "none", position: "relative" }}>
            <div style={{ fontSize: 11, color: "#444", marginBottom: 4 }}>0{i + 1}</div>
            <div style={{ fontSize: 13, color: activeStage === i ? "#cbf14a" : doneStage >= i ? "#7aaa3c" : "#666", transition: "color .3s" }}>{s}</div>
            <div style={{ position: "absolute", bottom: 0, left: 0, right: 0, height: 2, background: activeStage === i ? "#cbf14a" : doneStage >= i ? "#7aaa3c" : "transparent", transition: "background .3s" }} />
          </div>
        ))}
      </div>

      {/* Body */}
      <div style={{ padding: "28px 32px" }}>
        {/* Drop Zone */}
        <div
          style={{ border: `1px dashed ${dragOver ? "#555" : "#333"}`, borderRadius: 8, padding: "48px 24px", textAlign: "center", cursor: "pointer", background: dragOver ? "#161616" : "transparent", transition: "all .2s" }}
          onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
          onDragLeave={() => setDragOver(false)}
          onDrop={handleDrop}
          onClick={() => fileRef.current.click()}
        >
          <div style={{ fontSize: 28, color: "#aaa", marginBottom: 16 }}>↑</div>
          <div style={{ fontSize: 20, fontWeight: 500, marginBottom: 10 }}>Drop a document here</div>
          <div style={{ fontSize: 13, color: "#555", letterSpacing: ".03em" }}>.txt · .md · .csv · .json · .pdf (text will be extracted)</div>
          <input ref={fileRef} type="file" accept=".txt,.md,.csv,.json" style={{ display: "none" }} onChange={(e) => { const f = e.target.files[0]; if (f) { const r = new FileReader(); r.onload = ev => setText(ev.target.result); r.readAsText(f); } }} />
        </div>

        {/* Divider */}
        <div style={{ display: "flex", alignItems: "center", gap: 12, margin: "20px 0", color: "#444", fontSize: 12, letterSpacing: ".08em" }}>
          <div style={{ flex: 1, height: 1, background: "#222" }} /> or paste text below <div style={{ flex: 1, height: 1, background: "#222" }} />
        </div>

        {/* Textarea */}
        <textarea
          style={{ width: "100%", background: "#161616", border: "1px solid #252525", borderRadius: 8, color: "#d4d4d4", fontFamily: "'IBM Plex Mono', monospace", fontSize: 14, lineHeight: 1.7, padding: 16, resize: "vertical", minHeight: 130, outline: "none" }}
          placeholder="Paste any document — email, article, report, code, legal notice, research paper…"
          value={text}
          onChange={(e) => setText(e.target.value)}
        />

        {/* Samples */}
        <div style={{ display: "flex", flexWrap: "wrap", gap: 10, margin: "16px 0 4px", alignItems: "center" }}>
          <span style={{ fontSize: 12, color: "#555" }}>try sample:</span>
          {[["news","📰 News article"],["legal","⚖️ Legal notice"],["code","💻 Code snippet"],["medical","🩺 Medical report"],["email","📧 Business email"],["research","🔬 Research abstract"]].map(([k,l]) => (
            <button key={k} onClick={() => setText(SAMPLES[k])}
              style={{ background: "transparent", border: "1px solid #2a2a2a", borderRadius: 6, color: "#888", fontFamily: "'IBM Plex Mono', monospace", fontSize: 12, padding: "7px 14px", cursor: "pointer" }}
              onMouseEnter={e => { e.target.style.borderColor = "#444"; e.target.style.color = "#ccc"; }}
              onMouseLeave={e => { e.target.style.borderColor = "#2a2a2a"; e.target.style.color = "#888"; }}
            >{l}</button>
          ))}
        </div>

        {/* Classify Button */}
        <button
          onClick={classify}
          disabled={loading || !text.trim()}
          style={{ width: "100%", background: "transparent", border: "1px solid #333", borderRadius: 8, color: "#e8e8e8", fontFamily: "'IBM Plex Mono', monospace", fontSize: 14, fontWeight: 500, letterSpacing: ".04em", padding: 16, cursor: loading || !text.trim() ? "default" : "pointer", marginTop: 16, opacity: loading || !text.trim() ? .4 : 1, transition: "all .2s" }}
        >
          {loading ? "Classifying…" : "Classify Document"}
        </button>

        {/* Error */}
        {error && <div style={{ background: "#1a0f0f", border: "1px solid #3d1a1a", borderRadius: 8, color: "#e87070", fontSize: 12, padding: "12px 16px", marginTop: 12 }}>⚠ {error} — Make sure the FastAPI backend is running on localhost:8000. Run: <code>cd backend && uvicorn main:app --reload</code></div>}

        {/* Result */}
        {result && (
          <div style={{ marginTop: 24, border: "1px solid #222", borderRadius: 8, overflow: "hidden" }}>
            <div style={{ padding: "20px 24px", borderBottom: "1px solid #1e1e1e", display: "flex", justifyContent: "space-between", alignItems: "flex-start" }}>
              <div>
                <div style={{ fontSize: 11, color: "#555", letterSpacing: ".1em", marginBottom: 6 }}>PREDICTED CATEGORY</div>
                <div style={{ fontSize: 22, fontWeight: 500, color: CAT_COLORS[result.category] || "#aaa" }}>{result.category}</div>
              </div>
              <div style={{ textAlign: "right" }}>
                <div style={{ fontSize: 28, fontWeight: 500, color: cc }}>{(result.confidence * 100).toFixed(1)}%</div>
                <div style={{ fontSize: 11, color: cc, letterSpacing: ".08em", marginTop: 2 }}>{tier}</div>
              </div>
            </div>
            <div style={{ padding: "20px 24px" }}>
              <p style={{ fontSize: 13, color: "#888", lineHeight: 1.7, marginBottom: 16 }}>{result.explanation}</p>
              <div style={{ display: "flex", flexWrap: "wrap", gap: 6, marginBottom: 16 }}>
                {result.keywords.map(k => <span key={k} style={{ background: "#1a1a1a", border: "1px solid #252525", borderRadius: 4, color: "#777", fontSize: 11, padding: "3px 9px" }}>{k}</span>)}
              </div>
              <div style={{ display: "flex", gap: 24, paddingTop: 14, borderTop: "1px solid #1e1e1e" }}>
                {[["WORDS", result.word_count], ["CHARACTERS", result.char_count], ["MODEL", result.model]].map(([l, v]) => (
                  <div key={l}><div style={{ fontSize: 10, color: "#444", marginBottom: 3, letterSpacing: ".06em" }}>{l}</div><div style={{ fontSize: 12, color: "#777" }}>{v}</div></div>
                ))}
              </div>
            </div>
            <div style={{ padding: "16px 24px", borderTop: "1px solid #1e1e1e" }}>
              <div style={{ fontSize: 11, color: "#444", letterSpacing: ".1em", marginBottom: 14 }}>SCORE DISTRIBUTION</div>
              {top6.map(([cat, score]) => (
                <div key={cat} style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 8 }}>
                  <span style={{ fontSize: 11, color: "#666", minWidth: 170, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{cat}</span>
                  <div style={{ flex: 1, background: "#1a1a1a", borderRadius: 3, height: 6, overflow: "hidden" }}>
                    <div style={{ height: "100%", borderRadius: 3, background: CAT_COLORS[cat] || "#aaa", width: `${(score / top6[0][1] * 100).toFixed(1)}%`, transition: "width .5s" }} />
                  </div>
                  <span style={{ fontSize: 11, color: "#555", minWidth: 38, textAlign: "right" }}>{(score * 100).toFixed(1)}%</span>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* History */}
        {history.length > 0 && (
          <div style={{ marginTop: 24 }}>
            <div style={{ fontSize: 11, color: "#444", letterSpacing: ".1em", marginBottom: 10 }}>RECENT</div>
            {history.map((h, i) => (
              <div key={i} onClick={() => setResult(h.result)} style={{ display: "flex", alignItems: "center", gap: 10, padding: "8px 0", borderBottom: "1px solid #1a1a1a", cursor: "pointer" }}>
                <span style={{ background: (CAT_COLORS[h.result.category] || "#aaa") + "22", color: CAT_COLORS[h.result.category] || "#aaa", borderRadius: 4, fontSize: 10, fontWeight: 500, padding: "2px 8px", whiteSpace: "nowrap" }}>{h.result.category}</span>
                <span style={{ fontSize: 11, color: "#555", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{h.text}</span>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
