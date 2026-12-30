/* ==========================================================================
   מעבדת הבינה המלאכותית — מנועי ההדגמה והאינטראקציה
   100% Client-side Vanilla JS · Zero external API keys
   ========================================================================== */

(function (globalScope) {
  "use strict";

  /* ------------------------------------------------------------------------
     PURE SIMULATION ENGINES (exported for unit tests & browser UI)
     ------------------------------------------------------------------------ */

  function sigmoid(z) {
    return 1 / (1 + Math.exp(-z));
  }

  // Normalize repeated Hebrew/Latin letters (e.g., "אששש" -> "אש", "מדהייםם" -> "מדהים")
  function normalizeRepeatedChars(text) {
    return String(text || "").replace(/([\u0590-\u05FFa-zA-Z])\1+/g, "$1");
  }

  // Demo 1A: Brittle Rule-Based if/else classifier
  function classifyRuleBased(rawText) {
    const text = String(rawText || "").trim();
    const posWords = ["טוב", "מעולה", "נהדר", "כיף", "מדהים", "שמח", "אהבתי", "מצוין"];
    const negWords = ["גרוע", "רע", "נורא", "משעמם", "קשה", "עצוב", "שונא", "נכשל"];
    const words = text.replace(/[.,!?"'״׳()]/g, " ").split(/\s+/).filter(Boolean);

    const matchedPos = words.filter((w) => posWords.includes(w));
    const matchedNeg = words.filter((w) => negWords.includes(w));

    const traceLines = [];
    traceLines.push(`tokens = [${words.slice(0, 6).join(", ")}${words.length > 6 ? ", ..." : ""}]`);
    traceLines.push(`if exactMatch(POS_LIST) -> [${matchedPos.join(", ") || "none"}]`);
    traceLines.push(`if exactMatch(NEG_LIST) -> [${matchedNeg.join(", ") || "none"}]`);

    let label = "neutral";
    let labelHe = "ניטרלי / לא זוהה 🤷";
    if (matchedPos.length > 0 && matchedNeg.length > 0) {
      label = "mixed";
      labelHe = "מעורב (חיובי + שלילי)";
      traceLines.push("return MIXED");
    } else if (matchedPos.length > 0) {
      label = "positive";
      labelHe = "חיובי 😊";
      traceLines.push(`return POSITIVE // matched "${matchedPos[0]}"`);
    } else if (matchedNeg.length > 0) {
      label = "negative";
      labelHe = "שלילי 😞";
      traceLines.push(`return NEGATIVE // matched "${matchedNeg[0]}"`);
    } else {
      traceLines.push("return UNKNOWN // no hardcoded rule matched!");
    }

    return { label, labelHe, matchedPos, matchedNeg, trace: traceLines.join("\n") };
  }

  // Demo 1B: Pattern-Scoring ML-style classifier (subword, normalized slang, sarcasm, contrast)
  function classifyML(rawText) {
    const text = String(rawText || "").trim();
    const norm = normalizeRepeatedChars(text);
    const features = [];
    let score = 0;

    const addFeat = (name, weight) => {
      features.push({ name, weight });
      score += weight;
    };

    const patterns = [
      { re: /אש|🔥|פגז|אלוף|אלופה|מטורף|ברמות|תותח|מדהים|מעולה|נהדר|מצוין|אחלה|כיף|אהבתי|עזר/, label: "דפוס חיובי / סלנג", w: 0.65 },
      { re: /אש|פגז|אלוף|ברמות|🔥/, label: "סלנג חיובי + אימוג׳י", w: 0.35 },
      { re: /מדהי|ממש\s+טוב|עזר\s+לי/, label: "נורמליזציית תת-מילה", w: 0.25 },
      { re: /משעמם|גרוע|נורא|חופר|מעצבן|לא\s+הבנתי|כלום|נכשל|קשה|נתקע|באסה|רצח/, label: "דפוס שלילי", w: -0.68 },
      { re: /לא\s+הבנתי|משעמם\s+רצח|לא\s+טוב|לא\s+כיף/, label: "שלילה / העצמה שלילית", w: -0.45 },
      { re: /וואו.*כיף.*(נתקע|גשם|אוטובוס|נכשל|תקוע|איחור)|איזה\s+כיף\s+ש(נתקע|ירד|נשבר|בוטל)/, label: "תבנית סרקזם (הקשר)", w: -1.45 }
    ];

    for (const p of patterns) {
      if (p.re.test(norm) || p.re.test(text)) {
        addFeat(p.label, p.w);
      }
    }

    // Detect mixed sentiment with contrast word "אבל"
    const hasContrast = /אבל|מצד\s+שני|למרות/.test(norm);
    const hasPos = features.some((f) => f.weight > 0);
    const hasNeg = features.some((f) => f.weight < 0);
    if (hasContrast && hasPos && hasNeg) {
      addFeat("מילת ניגוד ('אבל')", 0.0);
      score = score * 0.35;
    }

    if (features.length === 0) {
      addFeat("ללא מאפיין חזק", 0);
    }

    const clamped = Math.max(-1, Math.min(1, score));
    let label = "neutral";
    let labelHe = "ניטרלי (ביטחון נמוך)";
    if (hasContrast && hasPos && hasNeg && Math.abs(clamped) < 0.38) {
      label = "mixed";
      labelHe = "מעורב — חיובי + ביקורת ⚖️";
    } else if (clamped >= 0.25) {
      label = "positive";
      labelHe = `חיובי 😊 (ביטחון ${Math.round(50 + clamped * 48)}%)`;
    } else if (clamped <= -0.25) {
      label = "negative";
      labelHe = `שלילי 😞 (ביטחון ${Math.round(50 + Math.abs(clamped) * 48)}%)`;
    }

    return { label, labelHe, score: clamped, features };
  }

  // Demo 2: Real k-NN 2D Classifier
  function knnPredict(points, qx, qy, k) {
    if (!points || points.length === 0) {
      return { predicted: null, confidence: 0, neighbors: [] };
    }
    const kk = Math.max(1, Math.min(k, points.length));
    const sorted = points
      .map((pt) => {
        const dx = pt.x - qx;
        const dy = pt.y - qy;
        return { pt, dist: Math.hypot(dx, dy) };
      })
      .sort((a, b) => a.dist - b.dist);

    const neighbors = sorted.slice(0, kk);
    let votesA = 0;
    let votesB = 0;
    for (const n of neighbors) {
      // slight distance weighting avoids ties cleanly
      const w = 1 / (n.dist + 0.02);
      if (n.pt.c === "A") votesA += w;
      else votesB += w;
    }
    const total = votesA + votesB;
    const predicted = votesA >= votesB ? "A" : "B";
    const confidence = total > 0 ? Math.max(votesA, votesB) / total : 0.5;
    return {
      predicted,
      confidence,
      neighbors: neighbors.map((n) => n.pt)
    };
  }

  // Demo 3: Neural Network Forward Pass ("Trip to Golan")
  function neuralForward({ temp, rain, light, wTemp, wRain, wLight }) {
    // Normalize inputs to [0, 1]
    const x1 = Math.max(0, 1 - Math.abs(temp - 22) / 18); // temp comfort around 22C
    const x2 = Math.max(0, Math.min(1, rain / 100));       // rain probability
    const x3 = Math.max(0, Math.min(1, (light - 2) / 12)); // daylight hours

    const zH1 = wTemp * x1 + (wRain * 1.0) * x2 - 0.20;
    const h1 = sigmoid(zH1);

    const zH2 = wLight * x3 + (wRain * 0.9) * x2 - 0.30;
    const h2 = sigmoid(zH2);

    const wOut1 = 3.0;
    const wOut2 = 2.8;
    const bOut = -2.75;
    const zOut = wOut1 * h1 + wOut2 * h2 + bOut;
    const prob = sigmoid(zOut);

    return {
      inputs: { x1, x2, x3 },
      hidden: { h1, h2 },
      output: { zOut, prob, wOut1, wOut2, bOut }
    };
  }

  // Demo 4A: Sub-word BPE-inspired Tokenizer (Hebrew + English)
  function hashTokenId(str) {
    let h = 2166136261;
    for (let i = 0; i < str.length; i++) {
      h ^= str.charCodeAt(i);
      h = Math.imul(h, 16777619);
    }
    return 1000 + (Math.abs(h) % 48000);
  }

  function splitHebrewWord(word) {
    if (word.length <= 3) return [word];
    const chunks = [];
    let rest = word;

    // Common Hebrew glued prefixes
    const prefixes = ["וכש", "ושה", "וה", "וב", "ול", "ומ", "כש", "שה", "ו", "ה", "ב", "ל", "מ", "ש", "כ"];
    for (const pre of prefixes) {
      if (rest.startsWith(pre) && rest.length - pre.length >= 3) {
        chunks.push(pre);
        rest = rest.slice(pre.length);
        break;
      }
    }

    // Common suffixes
    let suffix = "";
    const suffixes = ["יות", "יים", "ות", "ים", "ית", "תי", "נו", "הם", "הן"];
    for (const suf of suffixes) {
      if (rest.endsWith(suf) && rest.length - suf.length >= 3) {
        suffix = suf;
        rest = rest.slice(0, -suf.length);
        break;
      }
    }

    // Split remaining stem if long (mimics Hebrew BPE byte-pair fragmentation)
    while (rest.length > 4) {
      chunks.push(rest.slice(0, 3));
      rest = rest.slice(3);
    }
    if (rest) chunks.push(rest);
    if (suffix) chunks.push(suffix);
    return chunks;
  }

  function splitEnglishWord(word) {
    if (word.length <= 12) return [word]; // Most common English words are 1 token in GPT/Claude/Gemini!
    const m = word.match(/^(.+?)(ing|tion|ment|ness|ity|able|ible|ly)$/i);
    if (m && m[1].length >= 3) {
      return [m[1], m[2]];
    }
    const mid = Math.ceil(word.length / 2);
    return [word.slice(0, mid), word.slice(mid)];
  }

  function tokenizeSubwords(text) {
    const raw = String(text || "");
    if (!raw.trim()) return [];
    // Split into words, numbers, and punctuation
    const parts = raw.match(/[\u0590-\u05FF"״׳']+|[a-zA-Z]+(?:'[a-zA-Z]+)?|\d+|[^\s\u0590-\u05FFa-zA-Z\d]/g) || [];
    const tokens = [];
    for (const part of parts) {
      if (/^[\u0590-\u05FF"״׳']+$/.test(part)) {
        for (const sub of splitHebrewWord(part)) {
          tokens.push({ text: sub, id: hashTokenId(sub), lang: "he" });
        }
      } else if (/^[a-zA-Z]+/.test(part)) {
        for (const sub of splitEnglishWord(part)) {
          tokens.push({ text: sub, id: hashTokenId(sub.toLowerCase()), lang: "en" });
        }
      } else {
        tokens.push({ text: part, id: hashTokenId(part), lang: "sym" });
      }
    }
    return tokens;
  }

  // Demo 4B: Mathematical Softmax with Temperature scaling
  function softmaxWithTemperature(candidates, temperature) {
    if (!candidates || candidates.length === 0) return [];
    const T = Number(temperature);
    if (T <= 0.01) {
      let maxIdx = 0;
      for (let i = 1; i < candidates.length; i++) {
        if (candidates[i].logit > candidates[maxIdx].logit) maxIdx = i;
      }
      return candidates.map((c, idx) => ({
        ...c,
        prob: idx === maxIdx ? 1 : 0
      }));
    }
    const maxLogit = Math.max(...candidates.map((c) => c.logit));
    const exps = candidates.map((c) => Math.exp((c.logit - maxLogit) / T));
    const sumExp = exps.reduce((acc, v) => acc + v, 0);
    return candidates.map((c, idx) => ({
      ...c,
      prob: exps[idx] / sumExp
    }));
  }

  globalScope.AI_LAB_ENGINES = {
    sigmoid,
    normalizeRepeatedChars,
    classifyRuleBased,
    classifyML,
    knnPredict,
    neuralForward,
    tokenizeSubwords,
    softmaxWithTemperature
  };

  // Stop here if imported in Node test environment without DOM
  if (typeof document === "undefined") {
    return;
  }

  /* ------------------------------------------------------------------------
     BROWSER UI & ALL 8 INTERACTIVE MODULES
     ------------------------------------------------------------------------ */

  const DATA = window.AI_LAB_DATA;
  const STORAGE_KEY = "ai_lab_completed_v1";
  const completedSet = new Set();

  function loadProgress() {
    try {
      const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) || "[]");
      if (Array.isArray(saved)) {
        saved.forEach((id) => completedSet.add(id));
      }
    } catch (_) {
      // ignore storage restrictions
    }
  }

  function saveProgress() {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify([...completedSet]));
    } catch (_) {
      // ignore
    }
  }

  function markModuleDone(modId) {
    if (!completedSet.has(modId)) {
      completedSet.add(modId);
      saveProgress();
      renderProgressUI();
    }
  }

  function renderProgressUI() {
    const total = DATA.modules.length;
    const count = completedSet.size;
    const pct = Math.round((count / total) * 100);

    const headerCount = document.getElementById("headerProgressCount");
    const headerFill = document.getElementById("headerProgressFill");
    const sbLabel = document.getElementById("sidebarProgressLabel");
    const sbPct = document.getElementById("sidebarProgressPct");
    const sbFill = document.getElementById("sidebarProgressFill");
    const certLabs = document.getElementById("certPreviewLabs");

    if (headerCount) headerCount.textContent = `${count} / ${total}`;
    if (headerFill) headerFill.style.width = `${pct}%`;
    if (sbLabel) sbLabel.textContent = `${count} מתוך ${total} הושלמו`;
    if (sbPct) sbPct.textContent = `${pct}%`;
    if (sbFill) sbFill.style.width = `${pct}%`;
    if (certLabs) certLabs.textContent = `${count} / ${total}`;

    DATA.modules.forEach((m) => {
      const done = completedSet.has(m.id);
      const badge = document.querySelector(`[data-status-for="${m.id}"]`);
      if (badge) {
        badge.textContent = done ? "✓ הושלם" : "טרם הושלם";
        badge.classList.toggle("completed", done);
      }
      document.querySelectorAll(`[data-nav-target="${m.id}"]`).forEach((el) => {
        el.classList.toggle("done", done);
        const chk = el.querySelector(".nav-check");
        if (chk) chk.textContent = done ? "✓" : "";
      });
    });
  }

  function buildNavigation() {
    const desktopList = document.getElementById("desktopNavList");
    const drawerList = document.getElementById("drawerNavList");
    const mobileTrack = document.getElementById("mobilePillNav");

    const createSidebarItem = (m) => {
      const a = document.createElement("a");
      a.href = `#${m.id}`;
      a.className = "nav-item";
      a.dataset.navTarget = m.id;
      a.innerHTML = `<span class="nav-item-num">${m.num}</span><span class="nav-item-text">${m.short}</span><span class="nav-check" aria-hidden="true"></span>`;
      return a;
    };

    DATA.modules.forEach((m, i) => {
      const dItem = createSidebarItem(m);
      if (i === 0) dItem.classList.add("active");
      desktopList.appendChild(dItem);

      const drItem = createSidebarItem(m);
      drItem.addEventListener("click", () => closeMobileDrawer());
      drawerList.appendChild(drItem);

      const pill = document.createElement("a");
      pill.href = `#${m.id}`;
      pill.className = "mobile-pill-link" + (i === 0 ? " active" : "");
      pill.dataset.navTarget = m.id;
      pill.textContent = `${m.num}. ${m.short}`;
      mobileTrack.appendChild(pill);
    });

    // Scrollspy
    if ("IntersectionObserver" in window) {
      const observer = new IntersectionObserver(
        (entries) => {
          entries.forEach((entry) => {
            if (entry.isIntersecting) {
              const id = entry.target.id;
              document.querySelectorAll("[data-nav-target]").forEach((el) => {
                el.classList.toggle("active", el.dataset.navTarget === id);
              });
            }
          });
        },
        { rootMargin: "-25% 0px -60% 0px", threshold: 0.05 }
      );
      document.querySelectorAll(".module-section").forEach((sec) => observer.observe(sec));
    }
  }

  // Mobile Drawer & Teacher Modal
  const mobileMenuBtn = document.getElementById("mobileMenuBtn");
  const mobileDrawer = document.getElementById("mobileDrawer");
  const drawerBackdrop = document.getElementById("drawerBackdrop");
  const closeDrawerBtn = document.getElementById("closeDrawerBtn");

  function openMobileDrawer() {
    mobileDrawer.hidden = false;
    drawerBackdrop.hidden = false;
    mobileMenuBtn.setAttribute("aria-expanded", "true");
    closeDrawerBtn.focus();
  }
  function closeMobileDrawer() {
    mobileDrawer.hidden = true;
    drawerBackdrop.hidden = true;
    mobileMenuBtn.setAttribute("aria-expanded", "false");
  }

  const teacherBackdrop = document.getElementById("teacherModalBackdrop");
  const openTeacherBtn = document.getElementById("openTeacherModalBtn");
  const closeTeacherBtn = document.getElementById("closeTeacherModalBtn");
  const closeTeacherFooterBtn = document.getElementById("closeTeacherModalFooterBtn");

  function openTeacherModal() {
    teacherBackdrop.hidden = false;
    closeTeacherBtn.focus();
  }
  function closeTeacherModal() {
    teacherBackdrop.hidden = true;
    openTeacherBtn.focus();
  }

  function initChromeControls() {
    mobileMenuBtn.addEventListener("click", openMobileDrawer);
    closeDrawerBtn.addEventListener("click", closeMobileDrawer);
    drawerBackdrop.addEventListener("click", closeMobileDrawer);

    openTeacherBtn.addEventListener("click", openTeacherModal);
    closeTeacherBtn.addEventListener("click", closeTeacherModal);
    closeTeacherFooterBtn.addEventListener("click", closeTeacherModal);
    teacherBackdrop.addEventListener("click", (e) => {
      if (e.target === teacherBackdrop) closeTeacherModal();
    });

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        if (!teacherBackdrop.hidden) closeTeacherModal();
        if (!mobileDrawer.hidden) closeMobileDrawer();
      }
    });

    const resetHandler = () => {
      completedSet.clear();
      saveProgress();
      renderProgressUI();
      closeMobileDrawer();
    };
    document.getElementById("resetProgressBtn").addEventListener("click", resetHandler);
    document.getElementById("drawerResetBtn").addEventListener("click", resetHandler);
  }

  /* ------------------------------------------------------------------------
     MODULE 1: Timeline + Rule vs ML Demo
     ------------------------------------------------------------------------ */
  function initModule1() {
    const track = document.getElementById("timelineTrack");
    const detail = document.getElementById("timelineDetail");

    function selectMilestone(idx) {
      const item = DATA.timeline[idx];
      track.querySelectorAll(".tl-btn").forEach((b, i) => {
        b.classList.toggle("active", i === idx);
        b.setAttribute("aria-selected", String(i === idx));
      });
      detail.innerHTML = `
        <div class="tl-detail-head">
          <strong dir="ltr">${item.year}</strong>
          <h4>${item.label}</h4>
          <span class="tl-detail-badge">${item.badge}</span>
        </div>
        <p>${item.desc}</p>
        <p class="tl-example"><strong>בכיתה / בחיים:</strong> ${item.example}</p>
      `;
    }

    DATA.timeline.forEach((item, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "tl-btn" + (idx === 0 ? " active" : "");
      btn.setAttribute("role", "tab");
      btn.setAttribute("aria-selected", String(idx === 0));
      btn.innerHTML = `<span class="tl-year" dir="ltr">${item.year}</span><span class="tl-label">${item.label}</span>`;
      btn.addEventListener("click", () => selectMilestone(idx));
      track.appendChild(btn);
    });
    selectMilestone(0);

    // Demo 1: Rule vs ML
    const chipsWrap = document.getElementById("ruleMlChips");
    const input = document.getElementById("ruleMlInput");
    const form = document.getElementById("ruleMlForm");
    const ruleVerdict = document.getElementById("ruleVerdict");
    const ruleTrace = document.getElementById("ruleTrace");
    const mlVerdict = document.getElementById("mlVerdict");
    const mlFeatures = document.getElementById("mlFeatures");
    const mlScoreText = document.getElementById("mlScoreText");
    const mlScoreMarker = document.getElementById("mlScoreMarker");
    const insightBox = document.getElementById("ruleMlInsight");

    function verdictClass(label) {
      if (label === "positive") return "verdict-box verdict-pos";
      if (label === "negative") return "verdict-box verdict-neg";
      if (label === "mixed") return "verdict-box verdict-mix";
      return "verdict-box verdict-neu";
    }

    function evaluateSentence(text, customNote, fromUserAction) {
      const cleaned = String(text || "").trim();
      if (!cleaned) return;
      input.value = cleaned;

      const r = classifyRuleBased(cleaned);
      const m = classifyML(cleaned);

      ruleVerdict.className = verdictClass(r.label);
      ruleVerdict.textContent = r.labelHe;
      ruleTrace.textContent = r.trace;

      mlVerdict.className = verdictClass(m.label);
      mlVerdict.textContent = m.labelHe;
      mlFeatures.innerHTML = "";
      m.features.forEach((f) => {
        const span = document.createElement("span");
        span.className = "feat-pill " + (f.weight > 0 ? "feat-pos" : f.weight < 0 ? "feat-neg" : "feat-neu");
        const sign = f.weight > 0 ? "+" : "";
        span.innerHTML = `${f.name} <span dir="ltr">(${sign}${f.weight.toFixed(2)})</span>`;
        mlFeatures.appendChild(span);
      });

      mlScoreText.textContent = `score = ${m.score >= 0 ? "+" : ""}${m.score.toFixed(2)}`;
      const markerPct = ((m.score + 1) / 2) * 100;
      mlScoreMarker.style.left = `${Math.max(4, Math.min(96, markerPct))}%`;

      if (customNote) {
        insightBox.innerHTML = `<strong>🔍 מה ראינו כאן?</strong> ${customNote}`;
      } else if (r.label !== m.label) {
        insightBox.innerHTML = `<strong>🔍 הבדל חשוב!</strong> בוט החוקים החזיר <em>${r.labelHe}</em> כי הוא מחפש רק מילים מדויקות שהמתכנת רשם, בעוד שמודל הלמידה שקלל דפוסים והקשר והגיע ל-<em>${m.labelHe}</em>.`;
      } else {
        insightBox.innerHTML = `<strong>💡 שניהם הסכימו!</strong> כשמשתמשים במילים פשוטות מהמילון, גם חוקים עובדים — אבל ברגע שיש סלנג, סרקזם או שגיאת הקלדה, חוקים קשיחים נשברים.`;
      }

      if (fromUserAction) {
        markModuleDone("mod-1");
      }
    }

    DATA.ruleVsMlSamples.forEach((s, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "chip-btn" + (idx === 0 ? " active" : "");
      btn.textContent = s.text;
      btn.addEventListener("click", () => {
        chipsWrap.querySelectorAll(".chip-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        evaluateSentence(s.text, s.note, true);
      });
      chipsWrap.appendChild(btn);
    });

    form.addEventListener("submit", (e) => {
      e.preventDefault();
      chipsWrap.querySelectorAll(".chip-btn").forEach((b) => b.classList.remove("active"));
      evaluateSentence(input.value, null, true);
    });

    evaluateSentence(DATA.ruleVsMlSamples[0].text, DATA.ruleVsMlSamples[0].note, false);
  }

  /* ------------------------------------------------------------------------
     MODULE 2: Interactive 2D k-NN Classifier Canvas + Bias Experiment
     ------------------------------------------------------------------------ */
  function initModule2() {
    const canvas = document.getElementById("classifierCanvas");
    const ctx = canvas.getContext("2d");
    const kSlider = document.getElementById("clfKSlider");
    const kVal = document.getElementById("clfKVal");
    const trainBtn = document.getElementById("clfTrainBtn");
    const clearBtn = document.getElementById("clfClearBtn");
    const balancedBtn = document.getElementById("clfLoadBalancedBtn");
    const biasBtn = document.getElementById("clfLoadBiasBtn");
    const testResult = document.getElementById("clfTestResult");
    const insightBox = document.getElementById("clfInsight");

    let scenarioKey = "spam";
    let mode = "A"; // "A" | "B" | "test"
    let points = [];
    let isTrained = true;
    let testPoint = null;
    let k = 3;

    function getScenario() {
      return DATA.classifierScenarios[scenarioKey];
    }

    function syncScenarioLabels() {
      const sc = getScenario();
      document.getElementById("clfLabelA").textContent = sc.classA.label;
      document.getElementById("clfLabelB").textContent = sc.classB.label;
      document.getElementById("clfStatLabelA").textContent = sc.classA.label;
      document.getElementById("clfStatLabelB").textContent = sc.classB.label;
      document.getElementById("clfAxisX").textContent = `ציר X: ${sc.xLabel}`;
      document.getElementById("clfAxisY").textContent = `ציר Y: ${sc.yLabel}`;
      const dotB = document.querySelector(".dot-b");
      if (dotB) dotB.style.background = sc.classB.color;
    }

    function updateCounts() {
      const aCount = points.filter((p) => p.c === "A").length;
      const bCount = points.filter((p) => p.c === "B").length;
      document.getElementById("clfCountA").textContent = String(aCount);
      document.getElementById("clfCountB").textContent = String(bCount);
    }

    function drawCanvas() {
      const w = canvas.width;
      const h = canvas.height;
      const sc = getScenario();
      ctx.clearRect(0, 0, w, h);

      // Background
      ctx.fillStyle = "#F8FAFC";
      ctx.fillRect(0, 0, w, h);

      // Decision surface when trained and both classes or at least 1 point exists
      if (isTrained && points.length > 0) {
        const cols = 70;
        const rows = 45;
        const cw = w / cols;
        const ch = h / rows;
        const grid = [];

        for (let r = 0; r < rows; r++) {
          const rowArr = [];
          for (let c = 0; c < cols; c++) {
            const nx = (c + 0.5) / cols;
            const ny = 1 - (r + 0.5) / rows;
            const pred = knnPredict(points, nx, ny, k).predicted;
            rowArr.push(pred);
            ctx.fillStyle = pred === "A" ? sc.classA.fill : sc.classB.fill;
            ctx.fillRect(c * cw, r * ch, cw + 0.6, ch + 0.6);
          }
          grid.push(rowArr);
        }

        // Draw crisp decision boundary edges
        ctx.strokeStyle = "rgba(15, 23, 42, 0.32)";
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        for (let r = 0; r < rows; r++) {
          for (let c = 0; c < cols; c++) {
            if (c + 1 < cols && grid[r][c] !== grid[r][c + 1]) {
              const x = (c + 1) * cw;
              ctx.moveTo(x, r * ch);
              ctx.lineTo(x, (r + 1) * ch);
            }
            if (r + 1 < rows && grid[r][c] !== grid[r + 1][c]) {
              const y = (r + 1) * ch;
              ctx.moveTo(c * cw, y);
              ctx.lineTo((c + 1) * cw, y);
            }
          }
        }
        ctx.stroke();
      }

      // Subtle gridlines
      ctx.strokeStyle = "rgba(148, 163, 184, 0.28)";
      ctx.lineWidth = 1;
      for (let i = 1; i < 5; i++) {
        const gx = (w / 5) * i;
        const gy = (h / 5) * i;
        ctx.beginPath();
        ctx.moveTo(gx, 0);
        ctx.lineTo(gx, h);
        ctx.moveTo(0, gy);
        ctx.lineTo(w, gy);
        ctx.stroke();
      }

      // If testPoint exists & trained, draw dashed lines to its k nearest neighbors
      if (testPoint && isTrained && points.length > 0) {
        const res = knnPredict(points, testPoint.x, testPoint.y, k);
        const tx = testPoint.x * w;
        const ty = (1 - testPoint.y) * h;

        ctx.save();
        ctx.setLineDash([5, 4]);
        ctx.strokeStyle = "#4F46E5";
        ctx.lineWidth = 2;
        res.neighbors.forEach((nb) => {
          ctx.beginPath();
          ctx.moveTo(tx, ty);
          ctx.lineTo(nb.x * w, (1 - nb.y) * h);
          ctx.stroke();
        });
        ctx.restore();
      }

      // Draw training points
      points.forEach((pt) => {
        const px = pt.x * w;
        const py = (1 - pt.y) * h;
        ctx.beginPath();
        ctx.arc(px, py, 7.5, 0, Math.PI * 2);
        ctx.fillStyle = pt.c === "A" ? sc.classA.color : sc.classB.color;
        ctx.fill();
        ctx.lineWidth = 2.5;
        ctx.strokeStyle = "#FFFFFF";
        ctx.stroke();
      });

      // Draw test point marker
      if (testPoint) {
        const tx = testPoint.x * w;
        const ty = (1 - testPoint.y) * h;
        ctx.beginPath();
        ctx.arc(tx, ty, 11, 0, Math.PI * 2);
        ctx.fillStyle = "#4F46E5";
        ctx.fill();
        ctx.lineWidth = 3;
        ctx.strokeStyle = "#FFFFFF";
        ctx.stroke();
        ctx.fillStyle = "#FFFFFF";
        ctx.font = "bold 13px sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText("?", tx, ty + 0.5);
      }
    }

    function updateTestReadout() {
      const sc = getScenario();
      if (!testPoint || !isTrained || points.length === 0) return;
      const res = knnPredict(points, testPoint.x, testPoint.y, k);
      const clsInfo = res.predicted === "A" ? sc.classA : sc.classB;
      const pct = Math.round(res.confidence * 100);
      testResult.innerHTML = `
        <strong>🎯 תחזית המודל לנקודה החדשה:</strong><br/>
        <span style="color:${clsInfo.color};font-weight:800">${clsInfo.label}</span>
        (ביטחון <span dir="ltr">${pct}%</span> לפי <span dir="ltr">k=${Math.min(k, points.length)}</span> שכנים קרובים)
      `;
    }

    function loadPreset(type, markDone) {
      const sc = getScenario();
      points = sc[type].map((p) => ({ ...p }));
      isTrained = true;
      testPoint = type === "biased" ? { x: 0.42, y: 0.72 } : null;
      updateCounts();
      drawCanvas();
      if (type === "biased") {
        insightBox.hidden = false;
        insightBox.innerHTML = sc.biasInsight;
        updateTestReadout();
      } else {
        insightBox.hidden = true;
        testResult.innerHTML = `נטענו דוגמאות מאוזנות והמודל אומן! לחצו על <strong>"🔍 בדוק נקודה חדשה"</strong> או הוסיפו נקודות משלכם.`;
      }
      if (markDone) markModuleDone("mod-2");
    }

    canvas.addEventListener("click", (e) => {
      const rect = canvas.getBoundingClientRect();
      const nx = Math.max(0.03, Math.min(0.97, (e.clientX - rect.left) / rect.width));
      const ny = Math.max(0.03, Math.min(0.97, 1 - (e.clientY - rect.top) / rect.height));

      if (mode === "test") {
        testPoint = { x: nx, y: ny };
        if (!isTrained && points.length > 0) isTrained = true;
        drawCanvas();
        updateTestReadout();
      } else {
        points.push({ x: nx, y: ny, c: mode });
        updateCounts();
        drawCanvas();
        if (isTrained && testPoint) updateTestReadout();
      }
      markModuleDone("mod-2");
    });

    document.querySelectorAll("[data-clf-mode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        mode = btn.dataset.clfMode;
        document.querySelectorAll("[data-clf-mode]").forEach((b) => b.classList.toggle("active", b === btn));
      });
    });

    document.querySelectorAll("[data-scenario]").forEach((btn) => {
      btn.addEventListener("click", () => {
        scenarioKey = btn.dataset.scenario;
        document.querySelectorAll("[data-scenario]").forEach((b) => b.classList.toggle("active", b === btn));
        syncScenarioLabels();
        loadPreset("balanced", true);
      });
    });

    kSlider.addEventListener("input", () => {
      k = Number(kSlider.value);
      kVal.textContent = `k = ${k}`;
      if (isTrained) {
        drawCanvas();
        updateTestReadout();
      }
      markModuleDone("mod-2");
    });

    trainBtn.addEventListener("click", () => {
      if (points.length === 0) {
        testResult.textContent = "הוסיפו לפחות כמה נקודות על הלוח לפני האימון!";
        return;
      }
      isTrained = true;
      drawCanvas();
      testResult.innerHTML = `✅ <strong>המודל אומן על ${points.length} דוגמאות!</strong> עכשיו עברו ל-"🔍 בדוק נקודה חדשה" ולחצו בכל מקום על הלוח.`;
      if (testPoint) updateTestReadout();
      markModuleDone("mod-2");
    });

    balancedBtn.addEventListener("click", () => loadPreset("balanced", true));
    biasBtn.addEventListener("click", () => loadPreset("biased", true));
    clearBtn.addEventListener("click", () => {
      points = [];
      testPoint = null;
      isTrained = false;
      insightBox.hidden = true;
      updateCounts();
      drawCanvas();
      testResult.textContent = "הלוח נוקה! לחצו על הלוח כדי להוסיף דוגמאות משלכם ואז לחצו 'אמן מודל!'.";
    });

    syncScenarioLabels();
    loadPreset("balanced", false);
  }

  /* ------------------------------------------------------------------------
     MODULE 3: Live SVG Neural Network Playground
     ------------------------------------------------------------------------ */
  function initModule3() {
    const els = {
      temp: document.getElementById("nnTemp"),
      rain: document.getElementById("nnRain"),
      light: document.getElementById("nnLight"),
      wTemp: document.getElementById("nnWTemp"),
      wRain: document.getElementById("nnWRain"),
      wLight: document.getElementById("nnWLight")
    };
    const edgesGroup = document.getElementById("nnEdges");

    const presets = {
      balanced: { temp: 22, rain: 15, light: 10, wTemp: 1.6, wRain: -2.4, wLight: 1.8 },
      adventurer: { temp: 16, rain: 55, light: 8, wTemp: 0.6, wRain: -0.4, wLight: 2.2 },
      comfort: { temp: 29, rain: 30, light: 9, wTemp: 2.8, wRain: -3.0, wLight: 1.4 }
    };

    function renderNN(fromInteraction) {
      const state = {
        temp: Number(els.temp.value),
        rain: Number(els.rain.value),
        light: Number(els.light.value),
        wTemp: Number(els.wTemp.value),
        wRain: Number(els.wRain.value),
        wLight: Number(els.wLight.value)
      };

      document.getElementById("nnTempVal").textContent = `${state.temp}°C`;
      document.getElementById("nnRainVal").textContent = `${state.rain}%`;
      document.getElementById("nnLightVal").textContent = `${state.light}h`;
      document.getElementById("nnWTempVal").textContent = `${state.wTemp >= 0 ? "+" : ""}${state.wTemp.toFixed(1)}`;
      document.getElementById("nnWRainVal").textContent = `${state.wRain >= 0 ? "+" : ""}${state.wRain.toFixed(1)}`;
      document.getElementById("nnWLightVal").textContent = `${state.wLight >= 0 ? "+" : ""}${state.wLight.toFixed(1)}`;

      const res = neuralForward(state);
      const { x1, x2, x3 } = res.inputs;
      const { h1, h2 } = res.hidden;
      const { zOut, prob, wOut1, wOut2, bOut } = res.output;
      const pct = Math.round(prob * 100);

      document.getElementById("svgValIn1").textContent = x1.toFixed(2);
      document.getElementById("svgValIn2").textContent = x2.toFixed(2);
      document.getElementById("svgValIn3").textContent = x3.toFixed(2);
      document.getElementById("svgValH1").textContent = h1.toFixed(2);
      document.getElementById("svgValH2").textContent = h2.toFixed(2);
      document.getElementById("svgValOut").textContent = `${pct}%`;

      // Dynamic node shading
      document.getElementById("nodeH1").style.fill = `rgba(79, 70, 229, ${(0.08 + h1 * 0.25).toFixed(2)})`;
      document.getElementById("nodeH2").style.fill = `rgba(79, 70, 229, ${(0.08 + h2 * 0.25).toFixed(2)})`;
      document.getElementById("nodeOut").style.fill = prob >= 0.6
        ? "rgba(13, 148, 136, 0.22)"
        : prob >= 0.4
          ? "rgba(245, 158, 11, 0.22)"
          : "rgba(225, 29, 72, 0.18)";

      // Dynamic SVG edges
      const edgeDefs = [
        { x1: 520, y1: 88,  x2: 354, y2: 125, w: state.wTemp, lx: 438, ly: 96 },
        { x1: 520, y1: 180, x2: 354, y2: 125, w: state.wRain * 1.0, lx: 440, ly: 145 },
        { x1: 520, y1: 180, x2: 354, y2: 235, w: state.wRain * 0.9, lx: 440, ly: 222 },
        { x1: 520, y1: 272, x2: 354, y2: 235, w: state.wLight, lx: 438, ly: 266 },
        { x1: 286, y1: 125, x2: 137, y2: 180, w: wOut1, lx: 212, ly: 138 },
        { x1: 286, y1: 235, x2: 137, y2: 180, w: wOut2, lx: 212, ly: 224 }
      ];

      edgesGroup.innerHTML = edgeDefs
        .map((e) => {
          const stroke = e.w >= 0 ? "#0D9488" : "#E11D48";
          const width = Math.max(1.5, Math.min(7, 1.4 + Math.abs(e.w) * 1.7));
          const opacity = Math.max(0.3, Math.min(0.95, 0.28 + Math.abs(e.w) * 0.25));
          const sign = e.w >= 0 ? "+" : "";
          return `
            <line x1="${e.x1}" y1="${e.y1}" x2="${e.x2}" y2="${e.y2}" stroke="${stroke}" stroke-width="${width.toFixed(1)}" stroke-opacity="${opacity.toFixed(2)}" stroke-linecap="round" />
            <rect x="${e.lx - 18}" y="${e.ly - 10}" width="36" height="18" rx="6" fill="#FFFFFF" stroke="${stroke}" stroke-width="1" />
            <text x="${e.lx}" y="${e.ly + 3}" text-anchor="middle" class="edge-weight-label" direction="ltr" unicode-bidi="bidi-override">${sign}${e.w.toFixed(1)}</text>
          `;
        })
        .join("");

      const badge = document.getElementById("nnVerdictBadge");
      const probText = document.getElementById("nnProbText");
      const meterFill = document.getElementById("nnMeterFill");
      const formula = document.getElementById("nnFormula");

      probText.textContent = `${pct}%`;
      meterFill.style.width = `${pct}%`;

      if (prob >= 0.65) {
        badge.textContent = "🥾 יוצאים לטיול בגולן!";
        badge.style.background = "#DCFCE7";
        badge.style.color = "#166534";
      } else if (prob >= 0.42) {
        badge.textContent = "⛅ גבולי — בודקים תחזית שוב";
        badge.style.background = "#FEF3C7";
        badge.style.color = "#92400E";
      } else {
        badge.textContent = "☔ עדיף להישאר בכיתה היום";
        badge.style.background = "#FFF1F2";
        badge.style.color = "#9F1239";
      }

      formula.textContent = `z = (${wOut1.toFixed(1)} × ${h1.toFixed(2)}) + (${wOut2.toFixed(1)} × ${h2.toFixed(2)}) ${bOut.toFixed(2)} = ${zOut.toFixed(2)}  →  σ(z) = ${pct}%`;

      if (fromInteraction) markModuleDone("mod-3");
    }

    Object.values(els).forEach((slider) => {
      slider.addEventListener("input", () => renderNN(true));
    });

    document.querySelectorAll("[data-nn-preset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const p = presets[btn.dataset.nnPreset];
        Object.keys(p).forEach((k) => {
          els[k].value = p[k];
        });
        renderNN(true);
      });
    });

    renderNN(false);
  }

  /* ------------------------------------------------------------------------
     MODULE 4: Live Tokenizer (4A) + Next-Token Predictor & Temperature (4B)
     ------------------------------------------------------------------------ */
  function initModule4() {
    // --- 4A: Tokenizer ---
    const tokInput = document.getElementById("tokInput");
    const tokOutput = document.getElementById("tokOutput");
    const tokChipsWrap = document.getElementById("tokSampleChips");
    const palette = ["#CCFBF1", "#E0E7FF", "#FEF3C7", "#FCE7F3", "#DCFCE7", "#EDE9FE", "#FFEDD5"];

    function renderTokens(markDone) {
      const txt = tokInput.value;
      const tokens = tokenizeSubwords(txt);
      const words = txt.trim() ? txt.trim().split(/\s+/).length : 0;
      const ratio = words > 0 ? (tokens.length / words).toFixed(2) : "0.00";

      document.getElementById("tokCharCount").textContent = String(txt.length);
      document.getElementById("tokWordCount").textContent = String(words);
      document.getElementById("tokTokenCount").textContent = String(tokens.length);
      document.getElementById("tokRatio").textContent = ratio;

      tokOutput.innerHTML = "";
      if (tokens.length === 0) {
        tokOutput.innerHTML = `<span class="hint-text">הקלידו טקסט למעלה כדי לראות את הטוקנים...</span>`;
      } else {
        tokens.forEach((tk, idx) => {
          const chip = document.createElement("span");
          chip.className = "token-chip";
          chip.style.background = palette[idx % palette.length];
          const textDir = tk.lang === "en" ? ' dir="ltr"' : "";
          chip.innerHTML = `<span${textDir}>${escapeHtml(tk.text)}</span><span class="token-id" dir="ltr">#${tk.id}</span>`;
          tokOutput.appendChild(chip);
        });
      }
      if (markDone) markModuleDone("mod-4");
    }

    DATA.tokenizerSamples.forEach((s) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "chip-btn";
      btn.textContent = s.label;
      btn.addEventListener("click", () => {
        tokInput.value = s.text;
        renderTokens(true);
      });
      tokChipsWrap.appendChild(btn);
    });

    tokInput.addEventListener("input", () => renderTokens(true));
    renderTokens(false);

    // --- 4B: Next-Token Predictor + Temperature ---
    let currentTreeKey = "school";
    let stepIndex = 0;
    let chosenWords = [];

    const ntGenerated = document.getElementById("ntGeneratedText");
    const ntTempSlider = document.getElementById("ntTempSlider");
    const ntTempVal = document.getElementById("ntTempVal");
    const ntProbBars = document.getElementById("ntProbBars");
    const ntStepLabel = document.getElementById("ntStepLabel");
    const ntSampleBtn = document.getElementById("ntSampleBtn");
    const ntAutoBtn = document.getElementById("ntAutoCompleteBtn");
    const ntResetBtn = document.getElementById("ntResetBtn");

    function renderNextToken() {
      const tree = DATA.nextTokenTrees[currentTreeKey];
      const T = Number(ntTempSlider.value);
      ntTempVal.textContent = `T = ${T.toFixed(2)}`;

      // Render sentence with newly generated tokens highlighted
      ntGenerated.innerHTML =
        escapeHtml(tree.starter) +
        (chosenWords.length
          ? " " + chosenWords.map((w) => `<span class="nt-new-word">${escapeHtml(w)}</span>`).join(" ")
          : ' <span class="hint-text">...</span>');

      const totalSteps = tree.steps.length;
      if (stepIndex >= totalSteps) {
        ntStepLabel.textContent = "המשפט הושלם! לחצו 'התחל מחדש' או שנו טמפרטורה ונסו שוב.";
        ntProbBars.innerHTML = `<div class="insight-callout">✅ <strong>המשפט נוצר טוקן אחרי טוקן!</strong> שנו את הטמפרטורה ל-<span dir="ltr">0.0</span> מול <span dir="ltr">1.4</span> ולחצו <strong>"↺ התחל מחדש"</strong> כדי לראות את ההבדל.</div>`;
        ntSampleBtn.disabled = true;
        ntAutoBtn.disabled = true;
        return;
      }

      ntSampleBtn.disabled = false;
      ntAutoBtn.disabled = false;
      ntStepLabel.textContent = `צעד ${stepIndex + 1} מתוך ${totalSteps}`;

      const dist = softmaxWithTemperature(tree.steps[stepIndex].candidates, T);
      ntProbBars.innerHTML = "";
      dist.forEach((item) => {
        const pct = item.prob * 100;
        const row = document.createElement("button");
        row.type = "button";
        row.className = "prob-row";
        row.innerHTML = `
          <span class="prob-word">${escapeHtml(item.word)}</span>
          <span class="prob-bar-bg"><span class="prob-bar-fill" style="width:${Math.max(1.5, pct).toFixed(1)}%"></span></span>
          <span class="prob-pct" dir="ltr">${pct.toFixed(1)}%</span>
        `;
        row.addEventListener("click", () => {
          chosenWords.push(item.word);
          stepIndex += 1;
          renderNextToken();
          markModuleDone("mod-4");
        });
        ntProbBars.appendChild(row);
      });
    }

    function sampleOneWord() {
      const tree = DATA.nextTokenTrees[currentTreeKey];
      if (stepIndex >= tree.steps.length) return;
      const dist = softmaxWithTemperature(tree.steps[stepIndex].candidates, Number(ntTempSlider.value));
      const r = Math.random();
      let acc = 0;
      let picked = dist[0].word;
      for (const item of dist) {
        acc += item.prob;
        if (r <= acc) {
          picked = item.word;
          break;
        }
      }
      chosenWords.push(picked);
      stepIndex += 1;
      renderNextToken();
      markModuleDone("mod-4");
    }

    document.querySelectorAll("[data-nt-tree]").forEach((btn) => {
      btn.addEventListener("click", () => {
        currentTreeKey = btn.dataset.ntTree;
        stepIndex = 0;
        chosenWords = [];
        document.querySelectorAll("[data-nt-tree]").forEach((b) => b.classList.toggle("active", b === btn));
        renderNextToken();
        markModuleDone("mod-4");
      });
    });

    ntTempSlider.addEventListener("input", () => {
      renderNextToken();
      markModuleDone("mod-4");
    });
    ntSampleBtn.addEventListener("click", sampleOneWord);
    ntAutoBtn.addEventListener("click", () => {
      const tree = DATA.nextTokenTrees[currentTreeKey];
      while (stepIndex < tree.steps.length) {
        sampleOneWord();
      }
    });
    ntResetBtn.addEventListener("click", () => {
      stepIndex = 0;
      chosenWords = [];
      renderNextToken();
    });

    renderNextToken();
  }

  /* ------------------------------------------------------------------------
     MODULE 5: Hallucination Detective (6 Cases)
     ------------------------------------------------------------------------ */
  function initModule5() {
    const grid = document.getElementById("hallucinationGrid");
    const scoreEl = document.getElementById("hallucinationScore");
    const answers = {};

    function updateScore() {
      let correct = 0;
      const answeredCount = Object.keys(answers).length;
      for (const c of DATA.hallucinationCases) {
        if (answers[c.id] === c.isHallucination) correct += 1;
      }
      scoreEl.textContent = `${correct} / ${DATA.hallucinationCases.length}`;
      if (answeredCount >= 3) markModuleDone("mod-5");
    }

    DATA.hallucinationCases.forEach((c) => {
      const card = document.createElement("article");
      card.className = "case-card";
      card.innerHTML = `
        <span class="case-topic">${c.topic}</span>
        <p class="case-prompt">${c.prompt}</p>
        <p class="case-text">${c.text}</p>
        <div class="case-actions">
          <button type="button" class="btn btn-outline btn-sm" data-guess="false">✅ אמת</button>
          <button type="button" class="btn btn-amber btn-sm" data-guess="true">🚨 הזיה!</button>
        </div>
        <div class="case-feedback" hidden></div>
      `;

      const fb = card.querySelector(".case-feedback");
      card.querySelectorAll("[data-guess]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const guessHallucination = btn.dataset.guess === "true";
          answers[c.id] = guessHallucination;
          const isRight = guessHallucination === c.isHallucination;
          card.classList.remove("correct", "wrong");
          card.classList.add(isRight ? "correct" : "wrong");

          fb.hidden = false;
          fb.innerHTML = `
            <strong>${isRight ? "🎯 בול! זיהיתם נכון." : "👀 לא בדיוק — שימו לב:"}</strong>
            ${c.isHallucination ? `<span class="case-suspect">הפרט המומצא: ${c.suspectSnippet}</span>` : ""}
            <div style="margin-top:4px">${c.explanation}</div>
          `;
          updateScore();
        });
      });

      grid.appendChild(card);
    });
  }

  /* ------------------------------------------------------------------------
     MODULE 6: Prompt Engineering Lab (Before & After)
     ------------------------------------------------------------------------ */
  function initModule6() {
    let activeTaskKey = "history";
    const activeBlocks = {
      role: true,
      task: true,
      audience: true,
      format: false,
      constraints: false
    };

    const togglesWrap = document.getElementById("promptToggles");
    const assembledEl = document.getElementById("promptAssembledText");
    const qualityBadge = document.getElementById("promptQualityBadge");
    const beforeQuote = document.getElementById("promptBeforeQuote");
    const beforeOut = document.getElementById("promptBeforeOutput");
    const afterOut = document.getElementById("promptAfterOutput");
    const copyBtn = document.getElementById("copyPromptBtn");

    function getAssembledPlainText() {
      const task = DATA.promptTasks[activeTaskKey];
      const enabled = DATA.promptBlocksMeta.filter((m) => activeBlocks[m.key]);
      if (enabled.length === 0) return task.basePrompt;
      return enabled.map((m) => task.blocks[m.key]).join(" ");
    }

    function renderPromptLab(markDone) {
      const task = DATA.promptTasks[activeTaskKey];

      // Render toggle cards
      togglesWrap.innerHTML = "";
      DATA.promptBlocksMeta.forEach((meta) => {
        const isOn = activeBlocks[meta.key];
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "prompt-toggle-card" + (isOn ? " active" : "");
        btn.setAttribute("aria-pressed", String(isOn));
        btn.innerHTML = `
          <div class="pt-head">
            <span class="pt-num" style="background:${meta.color}">${meta.badge}</span>
            <span class="pt-switch">${isOn ? "מופעל ✓" : "כבוי"}</span>
          </div>
          <span class="pt-label">${meta.label}</span>
        `;
        btn.addEventListener("click", () => {
          activeBlocks[meta.key] = !activeBlocks[meta.key];
          renderPromptLab(true);
        });
        togglesWrap.appendChild(btn);
      });

      // Render assembled prompt
      const enabled = DATA.promptBlocksMeta.filter((m) => activeBlocks[m.key]);
      const count = enabled.length;

      if (count === 0) {
        assembledEl.innerHTML = `<span class="p-chunk" style="background:rgba(225,29,72,0.28)">${escapeHtml(task.basePrompt)}</span>`;
      } else {
        assembledEl.innerHTML = enabled
          .map((m) => `<span class="p-chunk" style="background:${m.color}40;border-bottom:2px solid ${m.color}">${escapeHtml(task.blocks[m.key])}</span>`)
          .join(" ");
      }

      // Quality badge
      qualityBadge.className = "quality-badge";
      if (count === 5) {
        qualityBadge.textContent = "רמה: מעולה! (5/5 אבני בניין)";
        qualityBadge.classList.add("q-great");
      } else if (count >= 3) {
        qualityBadge.textContent = `רמה: חזק (${count}/5 אבני בניין)`;
        qualityBadge.classList.add("q-good");
      } else if (count >= 1) {
        qualityBadge.textContent = `רמה: בינוני (${count}/5 אבני בניין)`;
        qualityBadge.classList.add("q-mid");
      } else {
        qualityBadge.textContent = "רמה: חלש (0/5 — עמום מדי)";
      }

      // Before vs After simulated outputs
      beforeQuote.textContent = `פרומפט בסיסי: "${task.basePrompt}"`;
      beforeOut.textContent = task.weakOutput;

      if (count === 0) {
        afterOut.textContent = task.weakOutput + "\n\n💡 הדליקו לפחות 2–3 אבני בניין למעלה כדי לראות את ההבדל!";
      } else if (count <= 2) {
        afterOut.textContent =
          task.strongOutput.slice(0, 3).join("\n") +
          "\n\n✨ כבר יותר טוב! הוסיפו גם פורמט ומגבלות כדי לקבל תשובה ממוקדת באמת.";
      } else if (count <= 4) {
        afterOut.textContent = task.strongOutput.slice(0, Math.max(4, task.strongOutput.length - 1)).join("\n");
      } else {
        afterOut.textContent = task.strongOutput.join("\n");
      }

      if (markDone) markModuleDone("mod-6");
    }

    document.querySelectorAll("[data-prompt-task]").forEach((btn) => {
      btn.addEventListener("click", () => {
        activeTaskKey = btn.dataset.promptTask;
        document.querySelectorAll("[data-prompt-task]").forEach((b) => b.classList.toggle("active", b === btn));
        renderPromptLab(true);
      });
    });

    copyBtn.addEventListener("click", async () => {
      const text = getAssembledPlainText();
      try {
        if (navigator.clipboard && navigator.clipboard.writeText) {
          await navigator.clipboard.writeText(text);
        } else {
          const ta = document.createElement("textarea");
          ta.value = text;
          document.body.appendChild(ta);
          ta.select();
          document.execCommand("copy");
          document.body.removeChild(ta);
        }
        copyBtn.textContent = "✓ הועתק ללוח!";
        setTimeout(() => {
          copyBtn.textContent = "📋 העתק פרומפט";
        }, 1800);
      } catch (_) {
        copyBtn.textContent = "סמנו והעתיקו למעלה";
      }
      markModuleDone("mod-6");
    });

    renderPromptLab(false);
  }

  /* ------------------------------------------------------------------------
     MODULE 7: Diffusion Denoising Canvas + Safety/Ethics Flip Cards
     ------------------------------------------------------------------------ */
  function initModule7() {
    const canvas = document.getElementById("diffusionCanvas");
    const ctx = canvas.getContext("2d");
    const W = canvas.width;
    const H = canvas.height;
    const slider = document.getElementById("diffStepSlider");
    const stepVal = document.getElementById("diffStepVal");
    const captionEl = document.getElementById("diffCaption");
    const playBtn = document.getElementById("diffPlayBtn");
    const resetBtn = document.getElementById("diffResetBtn");

    let activeScene = "golan";
    let playTimer = null;

    // Precompute deterministic static noise buffer (RGBA)
    const noiseData = new Uint8ClampedArray(W * H * 4);
    let seed = 421337;
    function nextRand() {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return seed / 4294967296;
    }
    for (let i = 0; i < noiseData.length; i += 4) {
      noiseData[i] = Math.floor(nextRand() * 255);
      noiseData[i + 1] = Math.floor(nextRand() * 255);
      noiseData[i + 2] = Math.floor(nextRand() * 255);
      noiseData[i + 3] = 255;
    }

    // Offscreen target canvas for crisp scene rendering
    const off = document.createElement("canvas");
    off.width = W;
    off.height = H;
    const octx = off.getContext("2d");

    // Secondary tiny canvas for coarse-to-fine denoising blur effect
    const blurCanvas = document.createElement("canvas");
    const bctx = blurCanvas.getContext("2d");

    function drawTargetScene(sceneName) {
      octx.clearRect(0, 0, W, H);
      if (sceneName === "golan") {
        // Golden sunset over Golan Heights & Kinneret
        const sky = octx.createLinearGradient(0, 0, 0, H * 0.68);
        sky.addColorStop(0, "#1E3A8A");
        sky.addColorStop(0.42, "#EA580C");
        sky.addColorStop(0.82, "#F59E0B");
        sky.addColorStop(1, "#FDE68A");
        octx.fillStyle = sky;
        octx.fillRect(0, 0, W, H);

        // Glowing setting sun
        const sunGrad = octx.createRadialGradient(W * 0.38, H * 0.48, 8, W * 0.38, H * 0.48, 86);
        sunGrad.addColorStop(0, "#FFFBEB");
        sunGrad.addColorStop(0.45, "#FDE047");
        sunGrad.addColorStop(1, "rgba(251, 146, 60, 0)");
        octx.fillStyle = sunGrad;
        octx.beginPath();
        octx.arc(W * 0.38, H * 0.48, 86, 0, Math.PI * 2);
        octx.fill();

        // Kinneret shimmering lake band
        const lake = octx.createLinearGradient(0, H * 0.56, 0, H * 0.78);
        lake.addColorStop(0, "#0E7490");
        lake.addColorStop(1, "#164E63");
        octx.fillStyle = lake;
        octx.fillRect(0, H * 0.56, W, H * 0.25);

        // Sun reflection on water
        octx.fillStyle = "rgba(253, 224, 71, 0.5)";
        for (let r = 0; r < 6; r++) {
          octx.fillRect(W * 0.32 + r * 4, H * 0.59 + r * 9, 64 - r * 7, 3);
        }

        // Distant Hermon / hills
        octx.fillStyle = "#334155";
        octx.beginPath();
        octx.moveTo(0, H * 0.62);
        octx.lineTo(W * 0.22, H * 0.46);
        octx.lineTo(W * 0.48, H * 0.58);
        octx.lineTo(W * 0.76, H * 0.36);
        octx.lineTo(W, H * 0.52);
        octx.lineTo(W, H);
        octx.lineTo(0, H);
        octx.closePath();
        octx.fill();

        // Foreground Golan basalt slopes
        octx.fillStyle = "#1E293B";
        octx.beginPath();
        octx.moveTo(0, H * 0.72);
        octx.quadraticCurveTo(W * 0.3, H * 0.64, W * 0.62, H * 0.76);
        octx.quadraticCurveTo(W * 0.85, H * 0.84, W, H * 0.70);
        octx.lineTo(W, H);
        octx.lineTo(0, H);
        octx.closePath();
        octx.fill();

        // Cypress trees silhouette
        const trees = [62, 90, 442, 472];
        octx.fillStyle = "#0F172A";
        trees.forEach((tx, idx) => {
          const th = idx % 2 === 0 ? 58 : 44;
          octx.beginPath();
          octx.moveTo(tx, H * 0.74 - th);
          octx.lineTo(tx - 11, H * 0.78);
          octx.lineTo(tx + 11, H * 0.78);
          octx.closePath();
          octx.fill();
        });
      } else if (sceneName === "robot") {
        // Warm school library background
        octx.fillStyle = "#FEF3C7";
        octx.fillRect(0, 0, W, H);

        // Bookshelves
        octx.fillStyle = "#92400E";
        octx.fillRect(24, 24, 150, 220);
        octx.fillRect(346, 24, 150, 220);
        const bookColors = ["#0D9488", "#4F46E5", "#E11D48", "#F59E0B", "#0284C7"];
        for (let row = 0; row < 4; row++) {
          const sy = 38 + row * 50;
          octx.fillStyle = "#78350F";
          octx.fillRect(32, sy + 36, 134, 6);
          octx.fillRect(354, sy + 36, 134, 6);
          for (let b = 0; b < 6; b++) {
            octx.fillStyle = bookColors[(row + b) % bookColors.length];
            octx.fillRect(38 + b * 20, sy + 4, 15, 32);
            octx.fillRect(360 + b * 20, sy + 4, 15, 32);
          }
        }

        // Desk
        octx.fillStyle = "#B45309";
        octx.fillRect(0, 242, W, 78);

        // Friendly Teal Robot
        // Antenna
        octx.strokeStyle = "#0F172A";
        octx.lineWidth = 4;
        octx.beginPath();
        octx.moveTo(260, 74);
        octx.lineTo(260, 48);
        octx.stroke();
        octx.fillStyle = "#F59E0B";
        octx.beginPath();
        octx.arc(260, 44, 8, 0, Math.PI * 2);
        octx.fill();

        // Head
        octx.fillStyle = "#0D9488";
        octx.beginPath();
        octx.roundRect(212, 74, 96, 74, 18);
        octx.fill();
        // Visor
        octx.fillStyle = "#0F172A";
        octx.beginPath();
        octx.roundRect(226, 92, 68, 34, 10);
        octx.fill();
        // Glowing happy eyes
        octx.fillStyle = "#5EEAD4";
        octx.beginPath();
        octx.arc(245, 109, 7, 0, Math.PI * 2);
        octx.arc(275, 109, 7, 0, Math.PI * 2);
        octx.fill();

        // Body
        octx.fillStyle = "#14B8A6";
        octx.beginPath();
        octx.roundRect(204, 154, 112, 88, 16);
        octx.fill();
        octx.fillStyle = "#EEF2FF";
        octx.fillRect(232, 174, 56, 30);

        // Open glowing book
        octx.fillStyle = "#4F46E5";
        octx.beginPath();
        octx.moveTo(196, 250);
        octx.lineTo(260, 232);
        octx.lineTo(324, 250);
        octx.lineTo(318, 272);
        octx.lineTo(260, 258);
        octx.lineTo(202, 272);
        octx.closePath();
        octx.fill();
        octx.fillStyle = "#FFFFFF";
        octx.fillRect(214, 240, 40, 16);
        octx.fillRect(266, 240, 40, 16);
      } else {
        // Space scene: spacecraft above the Moon
        const bg = octx.createLinearGradient(0, 0, 0, H);
        bg.addColorStop(0, "#020617");
        bg.addColorStop(1, "#1E1B4B");
        octx.fillStyle = bg;
        octx.fillRect(0, 0, W, H);

        // Stars
        octx.fillStyle = "#FFFFFF";
        const stars = [[40,34],[95,70],[160,28],[220,62],[310,40],[400,52],[465,30],[490,110],[70,130],[360,120],[140,110],[275,92]];
        stars.forEach(([sx, sy], i) => {
          octx.beginPath();
          octx.arc(sx, sy, i % 3 === 0 ? 2.4 : 1.4, 0, Math.PI * 2);
          octx.fill();
        });

        // Rising Earth
        octx.fillStyle = "#0284C7";
        octx.beginPath();
        octx.arc(420, 88, 36, 0, Math.PI * 2);
        octx.fill();
        octx.fillStyle = "#22C55E";
        octx.beginPath();
        octx.arc(412, 82, 13, 0, Math.PI * 2);
        octx.arc(432, 98, 9, 0, Math.PI * 2);
        octx.fill();

        // Moon surface arc
        octx.fillStyle = "#CBD5E1";
        octx.beginPath();
        octx.arc(W * 0.5, H + 150, 290, Math.PI, 0);
        octx.fill();
        // Moon craters
        octx.fillStyle = "#94A3B8";
        [[140,265,22],[250,245,16],[355,260,26],[430,295,14]].forEach(([cx, cy, cr]) => {
          octx.beginPath();
          octx.ellipse(cx, cy, cr, cr * 0.5, 0, 0, Math.PI * 2);
          octx.fill();
        });

        // Spacecraft
        octx.save();
        octx.translate(230, 140);
        octx.rotate(-0.22);
        // Thruster flame
        octx.fillStyle = "#F59E0B";
        octx.beginPath();
        octx.moveTo(-54, -10);
        octx.lineTo(-96, 0);
        octx.lineTo(-54, 10);
        octx.closePath();
        octx.fill();
        // Fins
        octx.fillStyle = "#E11D48";
        octx.beginPath();
        octx.moveTo(-48, -16);
        octx.lineTo(-64, -34);
        octx.lineTo(-22, -16);
        octx.closePath();
        octx.fill();
        octx.beginPath();
        octx.moveTo(-48, 16);
        octx.lineTo(-64, 34);
        octx.lineTo(-22, 16);
        octx.closePath();
        octx.fill();
        // Hull
        octx.fillStyle = "#F8FAFC";
        octx.beginPath();
        octx.ellipse(0, 0, 62, 22, 0, 0, Math.PI * 2);
        octx.fill();
        // Window
        octx.fillStyle = "#0D9488";
        octx.beginPath();
        octx.arc(18, 0, 11, 0, Math.PI * 2);
        octx.fill();
        octx.restore();
      }
    }

    const stepCaptions = [
      "שלב 0: רעש סטטי אקראי לחלוטין — המודל עוד לא הוציא אף צורה.",
      "שלב 1–2: המודל מזהה מהפרומפט רק את כתמי הצבע הכלליים והרקע.",
      "שלב 3–4: צורות גדולות וקומפוזיציה מתחילות להופיע מתוך הערפל.",
      "שלב 5–6: עצמים עיקריים מקבלים גבולות ברורים והרעש יורד משמעותית.",
      "שלב 7–8: פרטים קטנים, תאורה וצללים מתחדדים בהדרגה.",
      "שלב 9–10: ליטוש סופי — הרעש נוקה לגמרי והתמונה חדה ומוכנה!"
    ];

    function renderDiffusionStep(step, markDone) {
      stepVal.textContent = `Step ${step} / 10`;
      const capIdx = step === 0 ? 0 : Math.min(5, Math.ceil(step / 2));
      captionEl.textContent = stepCaptions[capIdx];

      // Coarse-to-fine downscale/upscale for realistic latent denoising feel
      const factor = step === 10 ? 1 : Math.max(1, Math.round(18 - step * 1.7));
      const bw = Math.max(12, Math.floor(W / factor));
      const bh = Math.max(8, Math.floor(H / factor));
      blurCanvas.width = bw;
      blurCanvas.height = bh;
      bctx.imageSmoothingEnabled = true;
      bctx.drawImage(off, 0, 0, bw, bh);

      ctx.imageSmoothingEnabled = step >= 4;
      ctx.drawImage(blurCanvas, 0, 0, W, H);

      // Blend deterministic static noise based on remaining noise ratio
      const noiseWeight = Math.pow(1 - step / 10, 1.45);
      if (noiseWeight > 0.005) {
        const frame = ctx.getImageData(0, 0, W, H);
        const data = frame.data;
        const cleanWeight = 1 - noiseWeight;
        for (let i = 0; i < data.length; i += 4) {
          data[i] = data[i] * cleanWeight + noiseData[i] * noiseWeight;
          data[i + 1] = data[i + 1] * cleanWeight + noiseData[i + 1] * noiseWeight;
          data[i + 2] = data[i + 2] * cleanWeight + noiseData[i + 2] * noiseWeight;
        }
        ctx.putImageData(frame, 0, 0);
      }

      if (markDone) markModuleDone("mod-7");
    }

    function stopAnim() {
      if (playTimer) {
        clearInterval(playTimer);
        playTimer = null;
        playBtn.textContent = "▶ הפעל אנימציית יצירה";
      }
    }

    document.querySelectorAll("[data-diff-scene]").forEach((btn) => {
      btn.addEventListener("click", () => {
        stopAnim();
        activeScene = btn.dataset.diffScene;
        document.querySelectorAll("[data-diff-scene]").forEach((b) => b.classList.toggle("active", b === btn));
        drawTargetScene(activeScene);
        renderDiffusionStep(Number(slider.value), true);
      });
    });

    slider.addEventListener("input", () => {
      stopAnim();
      renderDiffusionStep(Number(slider.value), true);
    });

    playBtn.addEventListener("click", () => {
      if (playTimer) {
        stopAnim();
        return;
      }
      if (Number(slider.value) >= 10) slider.value = "0";
      playBtn.textContent = "⏸ עצור אנימציה";
      playTimer = setInterval(() => {
        const next = Number(slider.value) + 1;
        slider.value = String(next);
        renderDiffusionStep(next, true);
        if (next >= 10) stopAnim();
      }, 420);
    });

    resetBtn.addEventListener("click", () => {
      stopAnim();
      slider.value = "0";
      renderDiffusionStep(0, false);
    });

    drawTargetScene(activeScene);
    // Start at step 3 so students immediately see a partial noisy-to-clear preview on page load!
    slider.value = "3";
    renderDiffusionStep(3, false);

    // --- 7B: Ethics / Deepfake / Phishing Flip Cards ---
    const ethicsGrid = document.getElementById("ethicsGrid");
    const ethicsProgress = document.getElementById("ethicsProgressText");
    const flippedIndices = new Set();

    DATA.ethicsCards.forEach((card, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "ethics-card";
      btn.setAttribute("aria-expanded", "false");

      const renderCard = (isFlipped) => {
        btn.classList.toggle("flipped", isFlipped);
        btn.setAttribute("aria-expanded", String(isFlipped));
        btn.innerHTML = `
          <div class="ethics-top">
            <span class="ethics-icon" aria-hidden="true">${card.icon}</span>
            <span class="ethics-tag">${card.tag}</span>
          </div>
          <h4>${card.title}</h4>
          <p class="ethics-body">${isFlipped ? `<strong>✅ מה עושים?</strong> ${card.rule}` : card.front}</p>
          <span class="ethics-flip-hint">${isFlipped ? "↺ לחצו לחזרה לתרחיש" : "👆 לחצו לגלות את הכלל"}</span>
        `;
      };

      renderCard(false);
      btn.addEventListener("click", () => {
        const nowFlipped = !btn.classList.contains("flipped");
        renderCard(nowFlipped);
        flippedIndices.add(idx);
        ethicsProgress.innerHTML = `נבדקו <span dir="ltr">${flippedIndices.size} / ${DATA.ethicsCards.length}</span> כרטיסים`;
        if (flippedIndices.size >= 2) markModuleDone("mod-7");
      });

      ethicsGrid.appendChild(btn);
    });
  }

  /* ------------------------------------------------------------------------
     MODULE 8: Final Mastery Quiz + Printable Certificate
     ------------------------------------------------------------------------ */
  function initModule8() {
    const quizContainer = document.getElementById("quizContainer");
    const quizScoreText = document.getElementById("quizScoreText");
    const quizSummary = document.getElementById("quizSummary");
    const quizResetBtn = document.getElementById("quizResetBtn");

    const certNameInput = document.getElementById("certNameInput");
    const certClassInput = document.getElementById("certClassInput");
    const certTitleSelect = document.getElementById("certTitleSelect");
    const certPreviewName = document.getElementById("certPreviewName");
    const certPreviewClass = document.getElementById("certPreviewClass");
    const certPreviewRole = document.getElementById("certPreviewRole");
    const certPreviewScore = document.getElementById("certPreviewScore");
    const certPreviewDate = document.getElementById("certPreviewDate");
    const printCertBtn = document.getElementById("printCertBtn");

    const userAnswers = {};

    function updateDate() {
      const now = new Date();
      const dd = String(now.getDate()).padStart(2, "0");
      const mm = String(now.getMonth() + 1).padStart(2, "0");
      const yyyy = now.getFullYear();
      certPreviewDate.textContent = `${dd}.${mm}.${yyyy}`;
    }

    function updateCertificate() {
      const name = certNameInput.value.trim();
      const cls = certClassInput.value.trim();
      certPreviewName.textContent = name || "השם שלכם יופיע כאן";
      certPreviewClass.textContent = cls || "תלמידי תיכון · כיתות ט׳–י״ב";
      certPreviewRole.textContent = certTitleSelect.value;
    }

    function updateQuizScore() {
      let correct = 0;
      const total = DATA.quizQuestions.length;
      const answered = Object.keys(userAnswers).length;
      DATA.quizQuestions.forEach((q, idx) => {
        if (userAnswers[idx] === q.correct) correct += 1;
      });
      quizScoreText.textContent = `${correct} / ${total}`;
      certPreviewScore.textContent = `${correct} / ${total}`;

      if (answered === 0) {
        quizSummary.textContent = "ענו על השאלות למעלה כדי לראות את סיכום הציון שלכם.";
      } else if (answered < total) {
        quizSummary.textContent = `עניתם על ${answered} מתוך ${total} שאלות (נכונות עד כה: ${correct}). המשיכו!`;
      } else {
        const pct = Math.round((correct / total) * 100);
        if (pct >= 80) {
          quizSummary.textContent = `🏆 אלופים! עניתם נכון על ${correct}/${total} (${pct}%) — התעודה שלכם מוכנה למטה!`;
        } else {
          quizSummary.textContent = `👏 סיימתם את החידון עם ${correct}/${total} (${pct}%). עברו על ההסברים ונסו שוב לשפר ציון!`;
        }
        markModuleDone("mod-8");
      }
    }

    function renderQuiz() {
      quizContainer.innerHTML = "";
      DATA.quizQuestions.forEach((item, qIdx) => {
        const box = document.createElement("div");
        box.className = "quiz-q";
        box.innerHTML = `<h4><span dir="ltr">${qIdx + 1}.</span> ${item.q}</h4>`;

        const optsWrap = document.createElement("div");
        optsWrap.className = "quiz-options";

        const explainEl = document.createElement("div");
        explainEl.className = "quiz-explain";
        explainEl.hidden = true;

        item.options.forEach((optText, oIdx) => {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "quiz-opt";
          btn.textContent = optText;
          btn.addEventListener("click", () => {
            userAnswers[qIdx] = oIdx;
            optsWrap.querySelectorAll(".quiz-opt").forEach((b, i) => {
              b.classList.remove("opt-correct", "opt-wrong");
              if (i === item.correct) b.classList.add("opt-correct");
              else if (i === oIdx && oIdx !== item.correct) b.classList.add("opt-wrong");
            });
            explainEl.hidden = false;
            explainEl.innerHTML = `<strong>${oIdx === item.correct ? "✅ נכון!" : "💡 הסבר:"}</strong> ${item.explain}`;
            updateQuizScore();
          });
          optsWrap.appendChild(btn);
        });

        box.appendChild(optsWrap);
        box.appendChild(explainEl);
        quizContainer.appendChild(box);
      });
      updateQuizScore();
    }

    quizResetBtn.addEventListener("click", () => {
      Object.keys(userAnswers).forEach((k) => delete userAnswers[k]);
      renderQuiz();
    });

    certNameInput.addEventListener("input", updateCertificate);
    certClassInput.addEventListener("input", updateCertificate);
    certTitleSelect.addEventListener("change", updateCertificate);
    printCertBtn.addEventListener("click", () => {
      markModuleDone("mod-8");
      window.print();
    });

    updateDate();
    updateCertificate();
    renderQuiz();
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  /* ------------------------------------------------------------------------
     BOOT
     ------------------------------------------------------------------------ */
  document.addEventListener("DOMContentLoaded", () => {
    loadProgress();
    buildNavigation();
    initChromeControls();
    initModule1();
    initModule2();
    initModule3();
    initModule4();
    initModule5();
    initModule6();
    initModule7();
    initModule8();
    renderProgressUI();
  });
})(typeof window !== "undefined" ? window : globalThis);
