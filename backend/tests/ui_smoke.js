// Runs the page's real script in Node with a fake browser and checks every screen renders without errors.
//   node backend/tests/ui_smoke.js          (optional; needs Node.js)
const fs = require("fs"), path = require("path"), vm = require("vm");
const html = fs.readFileSync(path.join(__dirname, "..", "..", "frontend", "index.html"), "utf8");
const js = html.split("<script>")[1].split("</script>")[0];
const els = {};
const el = () => ({ innerHTML: "", textContent: "", value: "", checked: true, disabled: false, style: {}, className: "", dataset: {},
  classList: { add() {}, remove() {}, toggle() {} }, focus() {}, addEventListener() {}, scrollIntoView() {}, firstElementChild: { scrollIntoView() {} },
  getContext: () => new Proxy({}, { get: () => () => {} }) });
const calls = [];
Object.assign(globalThis, {
  document: { getElementById: (i) => els[i] || (els[i] = el()), querySelectorAll: () => [], addEventListener() {}, createElement: el, hidden: false,
    body: { classList: { toggle(n, v) { globalThis.__lock = [n, v]; }, add() {}, remove() {}, contains: () => false } } },
  location: { hash: "" }, matchMedia: () => ({ matches: true }), innerWidth: 1000, innerHeight: 800, devicePixelRatio: 1,
  addEventListener() {}, scrollTo() {}, requestAnimationFrame: () => 0, cancelAnimationFrame() {}, confirm: () => true,
  URL: { createObjectURL: () => "" }, Blob: class {}, setTimeout: () => 0,
  fetch: async (url, opt) => { calls.push(url); globalThis.__last = opt; const r = globalThis.__route(url, opt || {}); return { ok: r.ok !== false, status: r.status || (r.ok === false ? 400 : 200), json: async () => r.body }; },
});
globalThis.__route = () => ({ ok: false, body: { detail: "x" } });
vm.runInThisContext(js + "\nglobalThis.__t={render,duelHtml,hitRow,analyze,duel,ask,example,duelExample,hist,recent,poll,api,graphHtml,friendlyAuth,doAuth,renderAuth,renderAccount,authMode,who,setSession:s=>{session=s},setCfg:c=>{CFG=c},go,getSession:()=>session,applyLock,locked}");
const T = globalThis.__t; let fails = 0;
const check = (name, cond) => { if (!cond) { fails++; console.log("FAIL", name); } else console.log("ok  ", name); };
const claim = (label, flagged) => ({ start: 0, end: 5, text: "A claim <b>x</b>", label, flagged, evidence: "Evidence text", source: { title: "T", url: "https://x", publisher: "W" } });
const res = (o = {}) => ({ summary: { review_level: "High", supported: 1, contradicted: 1, insufficient: 0, priority_claims: ["A claim"], problems: 1, note: "n" },
  spans: [{ start: 2, end: 9, confidence: 0.9 }, { start: 5, end: 12, confidence: 0.8 }], features: { frac_flagged: .3 }, claims: [claim("SUPPORTED", false), claim("CONTRADICTED", true)],
  sources: [{ title: "S", url: "https://x", publisher: "W" }], limitations: ["l"], ...o });
(async () => {
  const ans = "Hello <script>alert(1)</script> world answer";
  for (const [n, r] of [["full result", res()], ["no claims", res({ claims: [] })], ["no sources", res({ sources: [] })], ["no spans", res({ spans: [] })]]) {
    let h; try { h = T.render(r, ans); } catch (e) { h = null; console.log(e.message); }
    check("render " + n, typeof h === "string" && h.length > 100);
    check("render " + n + " escapes markup", h && !h.includes("<script>alert"));
  }
  const d = { winner: "a", headline: "A has fewer problems", reasons: ["r"], note: "n", a: { problems: 0, claims: 1, supported: 1, contradicted: 0, insufficient: 0, flagged_pct: 0 }, b: { problems: 2, claims: 2, supported: 0, contradicted: 2, insufficient: 0, flagged_pct: 40 } };
  check("duel render", T.duelHtml({ a: res(), b: res({ claims: [] }), duel: d, labels: ["A", "B"] }).includes("has fewer problems"));
  check("duel render (tie)", T.duelHtml({ a: res(), b: res(), duel: { ...d, winner: "tie", reasons: [] }, labels: ["<i>A</i>", "B"] }).includes("&lt;i&gt;"));
  check("history row", T.hitRow({ id: 1, question: "q <b>", ts: 1, result: res() }, 0).includes("&lt;b&gt;"));
  check("history row, old format", typeof T.hitRow({ id: 1, question: "q", ts: 1, result: { spans: [] } }, 0) === "string");
  // empty-form messages
  for (const [fn, ids, box, want] of [[T.analyze, {}, "res", "question you asked"], [T.analyze, { q: "What is X?" }, "res", "ai answer"],
       [T.analyze, { q: "What is X?", a: "An answer here", c: "", us: false }, "res", "nothing to check"],
       [T.duel, {}, "dres", "question both chatbots"], [T.duel, { dq: "What is X?" }, "dres", "first answer"], [T.ask, { aqq: "" }, "ares", "type a question"]]) {
    for (const k of ["q", "a", "c", "dq", "da", "db", "dc", "aqq"]) document.getElementById(k).value = ids[k] || "";
    document.getElementById("us").checked = ids.us !== false; document.getElementById("dus").checked = true;
    await fn(); check("message: " + want, document.getElementById(box).innerHTML.toLowerCase().includes(want));
  }
  // server errors become readable text
  globalThis.__route = () => ({ ok: false, body: { detail: [{ msg: "bad" }] } });
  let msg = ""; try { await T.api("/x", { a: 1 }); } catch (e) { msg = e.message; } check("array detail is readable", msg === "bad");
  globalThis.__route = () => ({ ok: false, body: null }); msg = ""; try { await T.api("/x"); } catch (e) { msg = e.message; } check("empty error body is readable", msg.includes("Something went wrong"));
  const f = globalThis.fetch; globalThis.fetch = async () => { throw new TypeError("x"); }; msg = ""; try { await T.api("/x"); } catch (e) { msg = e.message; }
  check("network failure is readable", msg.includes("Cannot reach the server")); globalThis.fetch = f;
  // successful ask screen
  globalThis.__route = () => ({ body: { confident: false, summary: "S", evidence: [{ text: "t", url: "u", title: "T", publisher: "W" }], sources: [], type: "x", error: null } });
  document.getElementById("aqq").value = "who is x"; await T.ask(); check("ask shows low confidence", document.getElementById("ares").innerHTML.includes("Low confidence"));
  // ----- trust ring, evidence map, print -----
  const full = T.render(res(), ans);
  check("trust ring is shown", full.includes("class=ringbox") && full.includes('data-pct="50"'));
  check("evidence map is shown", full.includes("Evidence map") && full.includes("class=ge"));
  check("save as PDF button", full.includes("window.print()"));
  check("no ring without claims", !T.render(res({ claims: [] }), ans).includes("class=ringbox"));
  const gm = T.graphHtml(res({ claims: [claim("SUPPORTED", false), { ...claim("INSUFFICIENT EVIDENCE", false), source: null, evidence: null }, { ...claim("CONTRADICTED", true), text: "<script>x</script> " + "long ".repeat(30) }] }));
  check("map copes with claims that have no source and escapes markup", gm.includes("<svg") && !gm.includes("<script>x") && gm.includes("\u2026"));
  check("map is empty without claims", T.graphHtml(res({ claims: [] })) === "");
  // ----- accounts -----
  T.setCfg({ auth: false }); T.renderAuth(); check("accounts-off message", document.getElementById("auview").innerHTML.includes("not set up yet"));
  T.setCfg({ auth: true }); T.renderAuth(); const form = document.getElementById("auview").innerHTML;
  check("sign-in form has Google button and tabs", form.includes("Continue with Google") && form.includes("Create account") && form.includes("Forgot your password?"));
  T.authMode("up"); check("sign-up form asks for a name", document.getElementById("auview").innerHTML.includes("Your name")); T.authMode("in");
  const setf = (e, p) => { document.getElementById("aemail").value = e; document.getElementById("apass").value = p; document.getElementById("aname").value = ""; };
  setf("", "secret1"); await T.doAuth(); check("bad email message", document.getElementById("amsg").textContent.includes("valid email"));
  setf("not-an-email", "secret1"); await T.doAuth(); check("malformed email message", document.getElementById("amsg").textContent.includes("valid email"));
  setf("a@b.co", "123"); await T.doAuth(); check("short password message", document.getElementById("amsg").textContent.includes("6 characters"));
  setf("a@b.co", "secret1"); await T.doAuth(); check("not-configured message", document.getElementById("amsg").textContent.includes("not set up"));
  for (const [m, w] of [["Invalid login credentials", "Wrong email or password"], ["User already registered", "already exists"], ["Email not confirmed", "confirm your email"],
       ["Unsupported provider: provider is not enabled", "Google sign-in is not enabled"], ["email rate limit exceeded", "Too many attempts"], ["", "Something went wrong"]])
    check("friendly auth error: " + (m || "empty"), T.friendlyAuth(m).includes(w));
  T.setSession({ access_token: "tok123", user: { email: "a@b.co", user_metadata: { full_name: "<img src=x onerror=alert(1)>", avatar_url: "https://img/x.png" } } });
  await T.api("/history"); check("signed-in requests carry the token", globalThis.__last.headers.Authorization === "Bearer tok123");
  T.renderAccount(); const acct = document.getElementById("acct").innerHTML;
  check("account chip escapes the name and shows the photo", !acct.includes("<img src=x") && acct.includes("https://img/x.png") && acct.includes("Signed in"));
  T.renderAuth(); check("profile has sign out and history", document.getElementById("auview").innerHTML.includes("Sign out") && document.getElementById("auview").innerHTML.includes("Open my history"));
  T.setSession(null); await T.api("/history"); check("guest requests carry no token", !("Authorization" in globalThis.__last.headers));
  // ----- compound claims show which part lacked evidence -----
  const withParts = res({ claims: [{ ...claim("INSUFFICIENT EVIDENCE", false), parts: [{ text: "Python was created by <b>Guido</b>.", label: "INSUFFICIENT EVIDENCE" }, { text: "Python was first released in 1991.", label: "SUPPORTED" }] }] });
  const wp = T.render(withParts, ans);
  check("claim parts are listed and escaped", wp.includes("class=parts") && wp.includes("first released in 1991") && !wp.includes("<b>Guido"));
  check("claims without parts show no list", !T.render(res(), ans).includes("class=parts"));
  // ----- login wall -----
  T.setSession(null); T.setCfg({ auth: true, required: true, public_url: "https://app.example.com/" });
  T.go("ex"); check("signed-out visitors can only reach the login page", location.hash === "au");
  T.applyLock(); check("page is locked while signed out", globalThis.__lock[1] === true);
  T.renderAuth(); const lk = document.getElementById("auview").innerHTML;
  check("login wall: brand, Google, no guest link", lk.includes("authbrand") && lk.includes("Sign in to start verifying") && lk.includes("Continue with Google") && !lk.includes("continue as a guest"));
  T.setSession({ access_token: "t", user: { email: "a@b.co", user_metadata: {} } });
  T.go("ex"); check("signed-in users reach the app", location.hash === "ex");
  T.applyLock(); check("page unlocks when signed in", globalThis.__lock[1] === false);
  globalThis.__route = () => ({ ok: false, status: 401, body: { detail: "Your session has expired. Please sign in again." } });
  let m401 = ""; try { await T.api("/analyze", { a: 1 }); } catch (e) { m401 = e.message; }
  check("expired session: message shown, user signed out, login page shown", m401.includes("expired") && T.getSession() === null && location.hash === "au");
  T.setCfg({ auth: true, required: false }); T.renderAuth(); check("guest link only when login is optional", document.getElementById("auview").innerHTML.includes("continue as a guest"));
  T.setCfg({ auth: false, failed: true, required: false }); T.renderAuth(); check("server-down message", document.getElementById("auview").innerHTML.includes("Cannot reach the server"));
  T.setCfg({ auth: true, libfail: true, required: true }); T.renderAuth(); check("sign-in library failure message", document.getElementById("auview").innerHTML.includes("could not load"));
  check("expired email link message", T.friendlyAuth("Email link is invalid or has expired").includes("expired or was already used"));
  T.setCfg({ auth: false }); T.setSession(null);
  const page = document.body ? "" : html;
  check("no technical words in the visible page", !/\bCPU\b|\bCUDA\b|loaded on|Semantic search is/.test(html.replace(/<script>[\s\S]*<\/script>/, "").replace(/<style>[\s\S]*<\/style>/, "")));
  console.log(fails ? `\n${fails} UI check(s) FAILED` : "\nAll UI checks passed"); process.exit(fails ? 1 : 0);
})();
