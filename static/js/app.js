/**
 * SmartShield AI — Frontend Logic v3
 * ====================================
 * Message Scanner + Link Checker
 */

// ── Examples ──
const EXAMPLES = {
    spam1: "WINNER!! You have been selected to receive a £900 prize reward! To claim call 09061701461. Claim code KL341. Valid 12 hours only.",
    spam2: "Your Amazon account has been compromised! Click http://amazon-verify.phishing.com to secure your account immediately or it will be suspended.",
    spam3: "Make $5000 per week working from home! No experience needed! Limited spots available. Reply NOW to get started!",
    ham1: "Hey! Are you coming to the party tonight? I'll pick you up at 7. Let me know!",
    ham2: "Hi team, the meeting has been rescheduled to 3pm tomorrow. Please update your calendars. Thanks!"
};

const LINK_EXAMPLES = {
    phish1: "http://amaz0n-verify.account-secure.xyz/login",
    phish2: "http://192.168.1.45/banking/verify-account",
    phish3: "https://bit.ly/free-prize-claim",
    safe1: "https://www.google.com",
    safe2: "https://github.com/features"
};

// ── DOM References ──
const messageInput = document.getElementById('message-input');
const charCounter = document.getElementById('char-counter');
const analyzeBtn = document.getElementById('analyze-btn');
const errorBanner = document.getElementById('error-banner');
const linkInput = document.getElementById('link-input');
const linkBtn = document.getElementById('link-btn');
const linkErrorBanner = document.getElementById('link-error-banner');
const resultsEmpty = document.getElementById('results-empty');
const resultsLoading = document.getElementById('results-loading');
const resultsData = document.getElementById('results-data');
const linkResults = document.getElementById('link-results');
const scanCountEl = document.getElementById('scan-count');
const tabIndicator = document.getElementById('tab-indicator');

let scanCount = parseInt(localStorage.getItem('ss_scans') || '0');
let currentTab = 'message';
scanCountEl.textContent = scanCount;

// ── Tab Switching ──
function switchTab(tab) {
    currentTab = tab;
    // Update buttons
    document.querySelectorAll('.tab-btn').forEach(b => {
        b.classList.toggle('active', b.dataset.tab === tab);
    });
    // Move indicator
    tabIndicator.classList.toggle('tab-right', tab === 'link');
    // Show/hide content
    document.getElementById('tab-message').classList.toggle('active', tab === 'message');
    document.getElementById('tab-link').classList.toggle('active', tab === 'link');
    // Reset results panel to empty
    hideAllResults();
}

function hideAllResults() {
    resultsEmpty.style.display = 'flex';
    resultsLoading.style.display = 'none';
    resultsData.style.display = 'none';
    linkResults.style.display = 'none';
}

// ── Character counter ──
messageInput.addEventListener('input', function () {
    charCounter.textContent = this.value.length;
});

// ── Load examples ──
function loadExample(key) {
    clearError();
    messageInput.value = EXAMPLES[key];
    charCounter.textContent = EXAMPLES[key].length;
    messageInput.focus();
}

function loadLinkExample(key) {
    clearLinkError();
    linkInput.value = LINK_EXAMPLES[key];
    linkInput.focus();
}

// ══════════════════════════════════════
// MESSAGE SCANNER
// ══════════════════════════════════════

async function analyzeMessage() {
    const message = messageInput.value.trim();
    clearError();
    if (!message) {
        shakeElement(messageInput.closest('.textarea-shell'));
        showError('Please enter a message before analyzing.');
        return;
    }

    resultsEmpty.style.display = 'none';
    linkResults.style.display = 'none';
    resultsData.style.display = 'none';
    resultsLoading.style.display = 'flex';
    document.getElementById('scan-text').textContent = 'Scanning for threats...';
    analyzeBtn.disabled = true;
    animateLoadingSteps();

    try {
        const res = await fetch('/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ message })
        });
        if (!res.ok) throw new Error(`Server error: ${res.status}`);
        const data = await res.json();
        if (data.error) throw new Error(data.error);
        await sleep(500);
        bumpScanCount();
        displayMessageResults(data);
    } catch (err) {
        console.error(err);
        showError('Analysis failed: ' + err.message);
        resultsLoading.style.display = 'none';
        resultsEmpty.style.display = 'flex';
    } finally {
        analyzeBtn.disabled = false;
    }
}

function displayMessageResults(data) {
    resultsLoading.style.display = 'none';
    linkResults.style.display = 'none';
    const isSpam = data.prediction === 'spam';

    const strip = document.getElementById('verdict-strip');
    strip.className = 'verdict-strip ' + (isSpam ? 'is-spam' : 'is-safe');
    document.getElementById('verdict-emoji').textContent = isSpam ? '🚨' : '✅';
    document.getElementById('verdict-title').textContent = data.label;
    document.getElementById('verdict-sub').textContent = isSpam
        ? 'Risky patterns detected — proceed with caution'
        : 'No strong scam or phishing indicators found';
    const tag = document.getElementById('verdict-tag');
    tag.textContent = isSpam ? 'THREAT' : 'SAFE';
    tag.className = 'verdict-tag ' + (isSpam ? 'tag-spam' : 'tag-safe');

    animateGauge(data.confidence, isSpam);
    displayRiskLevel(data.risk_level);
    displayIndicators(data.important_words, isSpam);
    document.getElementById('norm-text').textContent = data.preprocessed_text;

    resultsData.style.display = 'flex';
}

// ══════════════════════════════════════
// LINK CHECKER
// ══════════════════════════════════════

async function checkLink() {
    const url = linkInput.value.trim();
    clearLinkError();
    if (!url) {
        shakeElement(linkInput.closest('.url-input-shell'));
        showLinkError('Please enter a URL to check.');
        return;
    }

    resultsEmpty.style.display = 'none';
    resultsData.style.display = 'none';
    linkResults.style.display = 'none';
    resultsLoading.style.display = 'flex';
    document.getElementById('scan-text').textContent = 'Analyzing link safety...';
    linkBtn.disabled = true;
    animateLoadingSteps('Parsing', 'Analyzing', 'Verdict');

    try {
        const res = await fetch('/check-link', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ url })
        });
        if (!res.ok) throw new Error(`Server error: ${res.status}`);
        const data = await res.json();
        if (data.error) throw new Error(data.error);
        await sleep(500);
        bumpScanCount();
        displayLinkResults(data);
    } catch (err) {
        console.error(err);
        showLinkError('Link check failed: ' + err.message);
        resultsLoading.style.display = 'none';
        resultsEmpty.style.display = 'flex';
    } finally {
        linkBtn.disabled = false;
    }
}

function displayLinkResults(data) {
    resultsLoading.style.display = 'none';
    resultsData.style.display = 'none';

    const verdictMap = {
        safe:        { emoji: '✅', title: 'Link Looks Safe', sub: 'No suspicious patterns found in this URL', tag: 'SAFE', tagClass: 'tag-safe', stripClass: 'is-safe' },
        mostly_safe: { emoji: '🟢', title: 'Mostly Safe', sub: 'Minor concerns but likely legitimate', tag: 'LOW RISK', tagClass: 'tag-safe', stripClass: 'is-safe' },
        caution:     { emoji: '⚠️', title: 'Proceed with Caution', sub: 'Some suspicious patterns detected', tag: 'CAUTION', tagClass: 'tag-spam', stripClass: 'is-spam' },
        suspicious:  { emoji: '🟠', title: 'Suspicious Link', sub: 'Multiple risk indicators found — avoid clicking', tag: 'SUSPICIOUS', tagClass: 'tag-spam', stripClass: 'is-spam' },
        dangerous:   { emoji: '🚨', title: 'Dangerous Link Detected', sub: 'High-risk phishing/scam indicators — do not visit', tag: 'DANGEROUS', tagClass: 'tag-spam', stripClass: 'is-spam' }
    };

    const v = verdictMap[data.verdict] || verdictMap.caution;
    const strip = document.getElementById('link-verdict-strip');
    strip.className = 'verdict-strip ' + v.stripClass;
    document.getElementById('link-verdict-emoji').textContent = v.emoji;
    document.getElementById('link-verdict-title').textContent = v.title;
    document.getElementById('link-verdict-sub').textContent = v.sub;
    const vtag = document.getElementById('link-verdict-tag');
    vtag.textContent = v.tag;
    vtag.className = 'verdict-tag ' + v.tagClass;

    // Domain info
    const dg = document.getElementById('domain-grid');
    dg.innerHTML = '';
    if (data.domain_info) {
        const fields = [
            ['Domain', data.domain_info.domain],
            ['Protocol', (data.domain_info.scheme || 'http').toUpperCase()],
            ['TLD', data.domain_info.tld],
            ['Path', data.domain_info.path || '/'],
            ['Subdomains', data.domain_info.subdomains || 0],
            ['Host', data.domain_info.hostname]
        ];
        fields.forEach(([k, val]) => {
            const item = document.createElement('div');
            item.className = 'domain-item';
            const keyEl = document.createElement('span');
            keyEl.className = 'domain-key';
            keyEl.textContent = k;
            const valEl = document.createElement('span');
            valEl.className = 'domain-val';
            valEl.textContent = val;
            item.appendChild(keyEl);
            item.appendChild(valEl);
            dg.appendChild(item);
        });
    }

    // Score bar
    const scoreBar = document.getElementById('link-score-bar');
    const scoreVal = document.getElementById('link-score-val');
    const score = data.score || 0;
    scoreBar.style.width = '0%';
    scoreBar.className = 'score-bar-fill';
    scoreVal.textContent = score + '/100';
    scoreVal.style.color = score >= 60 ? '#f87171' : score >= 40 ? '#fb923c' : score >= 20 ? '#fbbf24' : '#34d399';

    requestAnimationFrame(() => {
        setTimeout(() => {
            scoreBar.style.width = score + '%';
            if (score >= 60) scoreBar.classList.add('score-crit');
            else if (score >= 40) scoreBar.classList.add('score-high');
            else if (score >= 20) scoreBar.classList.add('score-med');
            else scoreBar.classList.add('score-low');
        }, 50);
    });

    // Findings
    const fl = document.getElementById('findings-list');
    fl.innerHTML = '';
    if (data.findings && data.findings.length) {
        data.findings.forEach((f, i) => {
            const item = document.createElement('div');
            item.className = 'finding-item sev-' + (f.severity || 'warning');
            item.style.animationDelay = (i * 0.06) + 's';

            const icon = document.createElement('span');
            icon.className = 'finding-icon';
            icon.textContent = f.severity === 'danger' ? '🔴' : f.severity === 'safe' ? '🟢' : '🟡';

            const body = document.createElement('div');
            body.className = 'finding-body';
            const label = document.createElement('div');
            label.className = 'finding-label';
            label.textContent = f.label;
            const detail = document.createElement('div');
            detail.className = 'finding-detail';
            detail.textContent = f.detail;
            body.appendChild(label);
            body.appendChild(detail);

            item.appendChild(icon);
            item.appendChild(body);
            fl.appendChild(item);
        });
    }

    linkResults.style.display = 'flex';
}

// ══════════════════════════════════════
// SHARED UTILITIES
// ══════════════════════════════════════

function animateGauge(confidence, isSpam) {
    const arc = document.getElementById('gauge-arc');
    const val = document.getElementById('gauge-val');
    const maxDash = 157;
    const target = (confidence / 100) * maxDash;
    const grad = document.getElementById('gauge-grad');
    if (grad) {
        const stops = grad.querySelectorAll('stop');
        if (isSpam) { stops[0].setAttribute('stop-color', '#eab308'); stops[1].setAttribute('stop-color', '#ef4444'); stops[2].setAttribute('stop-color', '#dc2626'); }
        else { stops[0].setAttribute('stop-color', '#22c55e'); stops[1].setAttribute('stop-color', '#06b6d4'); stops[2].setAttribute('stop-color', '#6366f1'); }
    }
    let start = performance.now();
    function step(now) {
        const p = Math.min((now - start) / 1000, 1);
        const e = 1 - Math.pow(1 - p, 3);
        arc.setAttribute('stroke-dasharray', `${e * target} ${maxDash}`);
        val.textContent = Math.round(e * confidence) + '%';
        if (p < 1) requestAnimationFrame(step);
    }
    requestAnimationFrame(step);
    val.style.color = isSpam ? '#f87171' : '#34d399';
}

function displayRiskLevel(level) {
    const cfg = {
        safe: { icon: '🟢', label: 'Safe', bars: 1, color: 'bar-green' },
        low: { icon: '🟡', label: 'Low', bars: 2, color: 'bar-yellow' },
        medium: { icon: '🟠', label: 'Medium', bars: 3, color: 'bar-orange' },
        high: { icon: '🔴', label: 'High', bars: 4, color: 'bar-red' },
        critical: { icon: '⛔', label: 'Critical', bars: 5, color: 'bar-red' }
    };
    const c = cfg[level] || cfg.safe;
    document.getElementById('risk-emoji').textContent = c.icon;
    document.getElementById('risk-name').textContent = c.label;
    for (let i = 1; i <= 5; i++) {
        const bar = document.getElementById(`rbar-${i}`);
        bar.className = 'rbar';
        if (i <= c.bars) setTimeout(() => bar.classList.add(c.color), i * 120);
    }
}

function displayIndicators(words, isSpam) {
    const grid = document.getElementById('ind-grid');
    grid.innerHTML = '';
    if (!words || !words.length) {
        const p = document.createElement('p');
        p.style.cssText = 'color:var(--text-3);font-size:0.72rem;';
        p.textContent = 'No significant indicators found.';
        grid.appendChild(p);
        return;
    }
    words.forEach((item, i) => {
        const tag = document.createElement('div');
        tag.className = `ind-tag ${isSpam ? 'tag-spam-word' : 'tag-safe-word'}`;
        tag.style.animationDelay = `${i * 0.06}s`;
        const wordSpan = document.createElement('span');
        wordSpan.textContent = item.word;
        const badge = document.createElement('span');
        badge.className = 'ind-badge';
        badge.textContent = item.source === 'signal' ? 'signal' : 'term';
        tag.appendChild(wordSpan);
        tag.appendChild(badge);
        grid.appendChild(tag);
    });
}

function animateLoadingSteps(s1, s2, s3) {
    const el1 = document.getElementById('step-1');
    const el2 = document.getElementById('step-2');
    const el3 = document.getElementById('step-3');
    if (s1) { el1.textContent = s1; el2.textContent = s2; el3.textContent = s3; }
    else { el1.textContent = 'Tokenizing'; el2.textContent = 'Classifying'; el3.textContent = 'Verdict'; }
    [el1, el2, el3].forEach(e => e.classList.remove('active'));
    el1.classList.add('active');
    setTimeout(() => el2.classList.add('active'), 350);
    setTimeout(() => el3.classList.add('active'), 700);
}

function bumpScanCount() {
    scanCount++;
    localStorage.setItem('ss_scans', scanCount);
    scanCountEl.textContent = scanCount;
}

function clearAll() {
    messageInput.value = '';
    charCounter.textContent = '0';
    hideAllResults();
    clearError();
    messageInput.focus();
}

function clearLink() {
    linkInput.value = '';
    hideAllResults();
    clearLinkError();
    linkInput.focus();
}

function scrollToInput() {
    document.getElementById('panel-input').scrollIntoView({ behavior: 'smooth', block: 'center' });
    if (currentTab === 'message') messageInput.focus();
    else linkInput.focus();
}

function shakeElement(el) {
    if (!el) return;
    el.style.animation = 'shake 0.4s ease-in-out';
    setTimeout(() => { el.style.animation = ''; }, 450);
}

function showError(msg) { if (errorBanner) { errorBanner.textContent = msg; errorBanner.style.display = 'block'; } }
function clearError() { if (errorBanner) { errorBanner.textContent = ''; errorBanner.style.display = 'none'; } }
function showLinkError(msg) { if (linkErrorBanner) { linkErrorBanner.textContent = msg; linkErrorBanner.style.display = 'block'; } }
function clearLinkError() { if (linkErrorBanner) { linkErrorBanner.textContent = ''; linkErrorBanner.style.display = 'none'; } }

function sleep(ms) { return new Promise(r => setTimeout(r, ms)); }

// Keyboard shortcuts
messageInput.addEventListener('keydown', function (e) {
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') { e.preventDefault(); analyzeMessage(); }
});
linkInput.addEventListener('keydown', function (e) {
    if (e.key === 'Enter') { e.preventDefault(); checkLink(); }
});

// Shake animation
const s = document.createElement('style');
s.textContent = `@keyframes shake{0%,100%{transform:translateX(0)}20%{transform:translateX(-5px)}40%{transform:translateX(5px)}60%{transform:translateX(-3px)}80%{transform:translateX(3px)}}`;
document.head.appendChild(s);

// Background orbs
(function () {
    const c = document.getElementById('bg-orbs');
    const colors = ['#6366f1', '#06b6d4', '#8b5cf6', '#3b82f6', '#a855f7'];
    for (let i = 0; i < 5; i++) {
        const orb = document.createElement('div');
        orb.className = 'orb';
        const size = 200 + Math.random() * 300;
        orb.style.width = size + 'px';
        orb.style.height = size + 'px';
        orb.style.left = Math.random() * 100 + '%';
        orb.style.top = Math.random() * 100 + '%';
        orb.style.background = colors[i % colors.length];
        orb.style.animationDelay = (Math.random() * 10) + 's';
        orb.style.animationDuration = (20 + Math.random() * 15) + 's';
        c.appendChild(orb);
    }
})();
