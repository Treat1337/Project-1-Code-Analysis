(function () {
  const SUPPORTED_LANGS = ["vi", "en"];
  const DEFAULT_LANG = "vi";
  const STORAGE_KEY = "ca_lang";

  const locales = window.__I18N_LOCALES__ || {};
  const listeners = new Set();

  function normalizeLang(raw) {
    const v = String(raw || "").trim().toLowerCase();
    return SUPPORTED_LANGS.includes(v) ? v : DEFAULT_LANG;
  }

  let currentLang = DEFAULT_LANG;
  try {
    const saved = localStorage.getItem(STORAGE_KEY);
    if (saved) {
      currentLang = normalizeLang(saved);
    }
  } catch (_) {
    currentLang = DEFAULT_LANG;
  }

  function getLang() {
    return currentLang;
  }

  function getLocale() {
    return currentLang === "en" ? "en-US" : "vi-VN";
  }

  function t(key, vars) {
    const dict = locales[currentLang] || locales[DEFAULT_LANG] || {};
    let str = dict[key];
    if (str === undefined) {
      str = (locales[DEFAULT_LANG] && locales[DEFAULT_LANG][key]) ??
        (locales.en && locales.en[key]) ??
        key;
    }
    if (vars && typeof vars === "object") {
      for (const [k, v] of Object.entries(vars)) {
        str = str.replace(new RegExp(`\\{${k}\\}`, "g"), String(v ?? ""));
      }
    }
    return str;
  }

  function applyDOMTranslations() {
    document.documentElement.lang = currentLang;
    document.title = t("app.title");

    document.querySelectorAll("[data-i18n]").forEach((el) => {
      const key = el.getAttribute("data-i18n");
      if (key) el.textContent = t(key);
    });
    document.querySelectorAll("[data-i18n-html]").forEach((el) => {
      const key = el.getAttribute("data-i18n-html");
      if (key) el.innerHTML = t(key);
    });
    document.querySelectorAll("[data-i18n-placeholder]").forEach((el) => {
      const key = el.getAttribute("data-i18n-placeholder");
      if (key) el.setAttribute("placeholder", t(key));
    });
    document.querySelectorAll("[data-i18n-title]").forEach((el) => {
      const key = el.getAttribute("data-i18n-title");
      if (key) el.setAttribute("title", t(key));
    });

    document.querySelectorAll(".lang-btn[data-lang]").forEach((btn) => {
      const active = btn.getAttribute("data-lang") === currentLang;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-pressed", active ? "true" : "false");
    });
  }

  function setLang(lang) {
    const next = normalizeLang(lang);
    currentLang = next;
    try {
      localStorage.setItem(STORAGE_KEY, next);
    } catch (_) {
      // Ignore storage errors (e.g. private mode)
    }
    applyDOMTranslations();
    listeners.forEach((cb) => {
      try {
        cb(next);
      } catch (err) {
        console.warn("i18n listener error:", err);
      }
    });
  }

  function onChange(cb) {
    if (typeof cb === "function") {
      listeners.add(cb);
    }
  }

  function formatDateTime(iso) {
    if (!iso) return "—";
    try {
      const d = new Date(iso);
      if (Number.isNaN(d.getTime())) return String(iso);
      return new Intl.DateTimeFormat(getLocale(), {
        dateStyle: "medium",
        timeStyle: "short",
      }).format(d);
    } catch (_) {
      return String(iso);
    }
  }

  function formatNumber(n) {
    const num = Number(n);
    if (Number.isNaN(num)) return String(n ?? 0);
    return new Intl.NumberFormat(getLocale()).format(num);
  }

  function translateBackendError(rawErr, statusCode) {
    const msg = String(rawErr || "").trim();
    const lower = msg.toLowerCase();

    if (statusCode === 401 || lower.includes("authentication required") || lower.includes("invalid or expired session")) {
      return t("error.UNAUTHORIZED");
    }
    if (statusCode === 403 || lower.includes("csrf")) {
      return t("error.CSRF_INVALID");
    }
    if (statusCode === 429 || lower.includes("too many requests")) {
      return t("error.RATE_LIMITED");
    }
    if (lower.includes("invalid credentials") || lower.includes("invalid username or password")) {
      return t("error.INVALID_CREDENTIALS");
    }
    if (lower.includes("username already") || lower.includes("already exists")) {
      return t("error.USERNAME_TAKEN");
    }
    if (lower.includes("password must") || lower.includes("weak password")) {
      return t("error.WEAK_PASSWORD");
    }
    if (lower.includes("timed out") || statusCode === 504) {
      return t("error.COMPILER_TIMEOUT");
    }
    if (lower.includes("unavailable") || statusCode === 502) {
      return t("error.COMPILER_UNAVAILABLE");
    }
    if (lower.includes("failed to fetch") || lower.includes("networkerror")) {
      return t("error.NETWORK_ERROR");
    }
    return msg || t("error.UNKNOWN");
  }

  window.i18n = {
    t,
    getLang,
    getLocale,
    setLang,
    onChange,
    applyDOMTranslations,
    formatDateTime,
    formatNumber,
    translateBackendError,
    SUPPORTED_LANGS,
  };
})();
