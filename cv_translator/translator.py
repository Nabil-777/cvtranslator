"""Language detection, inline style tagging, entity protection, and translation backends."""

from __future__ import annotations

import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Protocol

import httpx

from cv_translator.models import SpanStyle, StyledRun, TranslatableUnit, TranslationConfig

_FRENCH_ACCENTS_RE = re.compile(r"[éèêëàâçùûîïôœÉÈÊËÀÂÇÙÛÎÏÔŒ]")
_FRENCH_WORDS = {
    "expérience", "experiences", "compétences", "competences", "formation", "langues",
    "diplôme", "diplome", "ingénieur", "ingenieur", "développeur", "developpeur",
    "gestion", "projet", "projets", "depuis", "présent", "present", "avec", "dans",
    "pour", "chez", "stage", "université", "universite", "école", "ecole",
    "développement", "reseau", "réseau", "système", "systeme", "équipe", "equipe",
    "conception", "mise", "place", "outils", "données", "donnees", "maîtrise",
    "maitrise", "profil", "résumé", "resume", "entreprise", "poste", "mission",
    "missions", "bénévolat", "certifications", "loisirs", "centres", "intérêt",
}
_ENGLISH_WORDS = {
    "experience", "skills", "education", "languages", "engineer", "developer",
    "management", "project", "projects", "present", "with", "for", "from",
    "university", "bachelor", "master", "degree", "built", "designed", "developed",
    "managed", "led", "team", "worked", "responsibilities", "achievements",
    "summary", "profile", "about", "contact", "internship", "tools", "data",
    "systems", "network", "software", "cloud", "company", "senior", "junior",
}

_ENTITY_RE = re.compile(
    r"(https?://[^\s<>()]+|www\.[^\s<>()]+|[\w.+-]+@[\w-]+\.[\w.-]+)",
    re.IGNORECASE,
)
_TAG_TOKEN_RE = re.compile(r"<(/?)(b|s\d+)>")
_SEGMENT_SPLIT_RE = re.compile(r"(<[^>]+>|⟦\d+⟧)")

# Unambiguous tech/industry terms kept untranslated in EN <-> FR CVs (case-insensitive).
_TECH_TERMS_ALWAYS = sorted(
    {
        "frontend", "front-end", "front end", "backend", "back-end", "back end",
        "full-stack", "fullstack", "full stack", "devops", "devsecops", "mlops",
        "dataops", "finops", "gitops", "aiops", "ci/cd", "ui/ux", "ux/ui",
        "saas", "paas", "iaas", "graphql", "grpc", "websocket", "websockets",
        "microservices", "serverless", "sdk", "cli", "orm", "jwt", "oauth",
        "oauth2", "saml", "oidc", "rbac", "javascript", "typescript", "python",
        "golang", "kotlin", "scala", "elixir", "erlang", "haskell", "clojure",
        "powershell", "bash", "sql", "nosql", "pl/sql", "html5", "html",
        "css3", "css", "scss", "sass", "c++", "c#", ".net", "php", "solidity",
        "react native", "reactjs", "react.js", "next.js", "nextjs", "nuxt.js",
        "nuxtjs", "vue.js", "vuejs", "angular", "svelte", "node.js", "nodejs",
        "nestjs", "fastapi", "django", "flask", "spring boot", "laravel",
        "symfony", "ruby on rails", "tailwind css", "tailwindcss", "tailwind",
        "bootstrap", "redux", "zustand", "pytorch", "tensorflow", "keras",
        "scikit-learn", "pandas", "numpy", "polars", "langchain", "llamaindex",
        "hugging face", "opencv", "playwright", "cypress", "selenium", "jest",
        "pytest", "storybook", "electron", "aws", "gcp", "google cloud",
        "cloudflare", "vercel", "netlify", "heroku", "digitalocean", "docker",
        "kubernetes", "k8s", "terraform", "ansible", "pulumi", "vagrant",
        "packer", "prometheus", "grafana", "datadog", "splunk", "elasticsearch",
        "logstash", "kibana", "elk", "kafka", "rabbitmq", "redis", "memcached",
        "postgresql", "postgres", "mysql", "mariadb", "mongodb", "dynamodb",
        "cassandra", "snowflake", "databricks", "bigquery", "redshift",
        "apache spark", "airflow", "dbt", "flink", "hadoop", "github actions",
        "github", "gitlab", "bitbucket", "git", "jenkins", "circleci", "argocd",
        "nginx", "traefik", "haproxy", "envoy", "linux", "ubuntu", "debian",
        "centos", "red hat", "rhel", "vmware", "proxmox", "bgp", "ospf",
        "is-is", "isis", "mpls", "evpn", "vxlan", "vlan", "rstp", "sd-wan",
        "sdn", "tcp/ip", "http", "https", "dns", "dhcp", "vpn", "ipsec",
        "wireguard", "ssl", "tls", "ssh", "snmp", "netflow", "gnmi", "netconf",
        "yang", "cisco", "juniper", "arista", "fortinet", "palo alto",
        "pfsense", "wireshark", "nmap", "burp suite", "siem", "soar", "owasp",
        "pentest", "figma", "sketch", "adobe xd", "jira", "confluence",
        "power bi", "scrum", "kanban", "scrum master", "product owner",
        "tech lead", "zero trust", "pull request", "open source",
        "machine learning", "deep learning", "data science", "big data",
        "etl", "api", "apis", "rest", "restful", "framework", "frameworks",
        "tech stack", "cloud", "b2b", "b2c", "seo", "kpi", "kpis", "crm", "erp",
    },
    key=len,
    reverse=True,
)

# Capitalized unambiguous tech names (avoid matching lowercase English verbs like "react" or "rust")
_TECH_TERMS_CAPITALIZED = sorted(
    {"React", "Rust", "Swift", "Java", "Ruby", "Azure", "UI", "UX"},
    key=len,
    reverse=True,
)

# Ambiguous short terms preserved when appearing inside a skill/tech list
_TECH_TERMS_SKILL_LIST = sorted(
    {
        "Go", "Vue", "Spring", "Spark", "Vault", "Helm", "Notion", "Slack",
        "Linear", "Canva", "Express", "Remix", "Astro", "Chef", "Puppet",
        "Salt", "R",
    },
    key=len,
    reverse=True,
)
_SKILL_LIST_LABEL_RE = re.compile(
    r"^(?:skills?|technical skills?|stack|tech stack|technologies|tools|outils|comp[eé]tences|langages?|languages?)\s*:",
    re.IGNORECASE,
)


def detect_language(text: str) -> str:
    """Detect whether CV text is primarily 'en' or 'fr'."""
    if not text.strip():
        return "en"
    accent_hits = len(_FRENCH_ACCENTS_RE.findall(text))
    words = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ']+", text.lower())
    fr_hits = sum(1 for w in words if w in _FRENCH_WORDS)
    en_hits = sum(1 for w in words if w in _ENGLISH_WORDS)

    fr_score = fr_hits * 3 + accent_hits * 2
    en_score = en_hits * 3
    if fr_score > en_score:
        return "fr"
    return "en"


class TranslatorBackend(Protocol):
    def translate_batch(
        self,
        items: list[str],
        source_lang: str,
        target_lang: str,
        concise_mode: bool = True,
    ) -> list[str]: ...


class GoogleFreeTranslator:
    """Zero-config Google Translate GTX endpoint with caching and concurrency."""

    URL = "https://translate.googleapis.com/translate_a/single"

    def __init__(self) -> None:
        self._cache: dict[tuple[str, str, str], str] = {}
        self._client = httpx.Client(
            timeout=15.0,
            headers={"User-Agent": "Mozilla/5.0"},
        )

    def _translate_one(self, text: str, sl: str, tl: str) -> str:
        key = (sl, tl, text)
        if key in self._cache:
            return self._cache[key]

        last_err: Exception | None = None
        for attempt in range(3):
            try:
                resp = self._client.get(
                    self.URL,
                    params={"client": "gtx", "sl": sl, "tl": tl, "dt": "t", "q": text},
                )
                resp.raise_for_status()
                payload = resp.json()
                translated = "".join(seg[0] for seg in payload[0] if seg and seg[0])
                self._cache[key] = translated
                return translated
            except Exception as exc:
                last_err = exc
                time.sleep(0.35 * (attempt + 1))
        raise RuntimeError(f"Google free translation failed: {last_err}")

    def translate_batch(
        self,
        items: list[str],
        source_lang: str,
        target_lang: str,
        concise_mode: bool = True,
    ) -> list[str]:
        if not items:
            return []
        unique_items = list(dict.fromkeys(items))
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = {it: pool.submit(self._translate_one, it, source_lang, target_lang) for it in unique_items}
            results = {it: fut.result() for it, fut in futures.items()}
        return [results[it] for it in items]


class OpenAICompatTranslator:
    """LLM translator supporting OpenAI, Gemini OpenAI-compat, OpenRouter, or local Ollama."""

    def __init__(self, api_key: str, model: str | None = None, base_url: str | None = None) -> None:
        from openai import OpenAI

        kwargs: dict[str, str] = {"api_key": api_key or "ollama"}
        if base_url:
            kwargs["base_url"] = base_url
        self._client = OpenAI(**kwargs)
        self._model = model or "gpt-4o-mini"

    def translate_batch(
        self,
        items: list[str],
        source_lang: str,
        target_lang: str,
        concise_mode: bool = True,
    ) -> list[str]:
        if not items:
            return []

        src_name = "English" if source_lang == "en" else "French"
        tgt_name = "French" if target_lang == "fr" else "English"
        length_rule = (
            "Keep translations concise and close to the original character length (ideally <= +10%) so the CV fits on the exact same page layout."
            if concise_mode
            else "Translate accurately and naturally."
        )
        system_prompt = (
            f"You are an expert bilingual CV/resume translator translating from {src_name} to {tgt_name}.\n"
            "Rules:\n"
            "1. Preserve ALL inline XML-like tags such as <b>...</b>, <s1>...</s1>, and placeholders like ⟦0⟧ verbatim around the corresponding translated words.\n"
            "2. Do NOT translate company names, software/technology names, person names, URLs, emails, certifications, or industry tech loanwords (e.g. Frontend, Backend, Full-stack, DevOps, Cloud, CI/CD, Framework, React, Docker, Kubernetes).\n"
            "3. Use natural CV style (strong action verbs in English; clean professional CV phrasing in French with proper accents).\n"
            f"4. {length_rule}\n"
            'Return ONLY valid JSON of the form {"translations": ["...", "..."]} matching the exact input list length and order.'
        )

        # Chunk into batches of 25 items to keep prompts well within token limits
        outputs: list[str] = []
        chunk_size = 25
        for start in range(0, len(items), chunk_size):
            chunk = items[start : start + chunk_size]
            user_payload = json.dumps({"items": chunk}, ensure_ascii=False)
            resp = self._client.chat.completions.create(
                model=self._model,
                temperature=0.1,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_payload},
                ],
            )
            raw = resp.choices[0].message.content or "{}"
            data = json.loads(raw)
            translated = data.get("translations")
            if not isinstance(translated, list) or len(translated) != len(chunk):
                raise RuntimeError("LLM translator returned mismatched JSON translations count.")
            outputs.extend(str(x) for x in translated)
        return outputs


class DeepLTranslator:
    """DeepL API translator with native XML inline tag handling."""

    def __init__(self, api_key: str) -> None:
        self._api_key = api_key
        self._url = (
            "https://api-free.deepl.com/v2/translate"
            if api_key.endswith(":fx")
            else "https://api.deepl.com/v2/translate"
        )
        self._client = httpx.Client(timeout=20.0)

    def translate_batch(
        self,
        items: list[str],
        source_lang: str,
        target_lang: str,
        concise_mode: bool = True,
    ) -> list[str]:
        if not items:
            return []
        outputs: list[str] = []
        for start in range(0, len(items), 40):
            chunk = items[start : start + 40]
            resp = self._client.post(
                self._url,
                headers={"Authorization": f"DeepL-Auth-Key {self._api_key}"},
                json={
                    "text": chunk,
                    "source_lang": source_lang.upper(),
                    "target_lang": "FR" if target_lang == "fr" else "EN-US",
                    "tag_handling": "xml",
                },
            )
            resp.raise_for_status()
            data = resp.json()
            outputs.extend(t["text"] for t in data["translations"])
        return outputs


class MockTranslator:
    """Offline deterministic EN <-> FR dictionary translator for tests and dry runs."""

    _EN_TO_FR = {
        "experience": "Expérience professionnelle",
        "work experience": "Expérience professionnelle",
        "professional experience": "Expérience professionnelle",
        "skills": "Compétences",
        "technical skills": "Compétences techniques",
        "education": "Formation",
        "languages": "Langues",
        "summary": "Profil",
        "profile": "Profil",
        "projects": "Projets",
        "present": "Présent",
        "senior network engineer": "Ingénieur réseau senior",
        "senior software engineer": "Ingénieur logiciel senior",
        "software engineer": "Ingénieur logiciel",
        "network engineer": "Ingénieur réseau",
        "native": "Langue maternelle",
        "fluent": "Courant",
        "french": "Français",
        "english": "Anglais",
    }

    def __init__(self) -> None:
        self._fr_to_en = {v.lower(): k.title() for k, v in self._EN_TO_FR.items()}

    def _translate_plain(self, text: str, sl: str, tl: str) -> str:
        # Preserve inline tags while translating inner/outer text
        parts = _TAG_TOKEN_RE.split(text)
        # Re-split keeping tags intact
        tokens = re.split(r"(</?(?:b|s\d+)>)", text)
        out: list[str] = []
        table = self._EN_TO_FR if (sl == "en" and tl == "fr") else self._fr_to_en
        for tok in tokens:
            if not tok:
                continue
            if re.fullmatch(r"</?(?:b|s\d+)>", tok):
                out.append(tok)
                continue
            key = tok.strip().lower()
            if key in table:
                lead = tok[: len(tok) - len(tok.lstrip())]
                trail = tok[len(tok.rstrip()) :]
                out.append(lead + table[key] + trail)
            elif sl == "en" and tl == "fr":
                # Simple deterministic French-accented mock translation for testing glyphs & wrapping
                t = tok.replace("Developed", "Développé").replace("Designed", "Conçu").replace("Built", "Créé")
                t = t.replace("network", "réseau").replace("system", "système").replace("and", "et")
                t = t.replace("for", "pour").replace("with", "avec").replace("Present", "Présent")
                out.append(t)
            else:
                t = tok.replace("Développé", "Developed").replace("Conçu", "Designed").replace("Créé", "Built")
                t = t.replace("réseau", "network").replace("système", "system").replace("et", "and")
                t = t.replace("pour", "for").replace("avec", "with").replace("Présent", "Present")
                out.append(t)
        return "".join(out)

    def translate_batch(
        self,
        items: list[str],
        source_lang: str,
        target_lang: str,
        concise_mode: bool = True,
    ) -> list[str]:
        return [self._translate_plain(it, source_lang, target_lang) for it in items]


def build_backend(config: TranslationConfig) -> TranslatorBackend:
    """Instantiate configured translation backend."""
    if config.backend == "mock":
        return MockTranslator()
    if config.backend == "openai":
        api_key = config.api_key or os.environ.get("OPENAI_API_KEY", "")
        if not api_key and not config.base_url:
            raise ValueError("OpenAI backend requires an API key (or base_url for local Ollama).")
        return OpenAICompatTranslator(api_key=api_key, model=config.model, base_url=config.base_url)
    if config.backend == "deepl":
        api_key = config.api_key or os.environ.get("DEEPL_API_KEY", "")
        if not api_key:
            raise ValueError("DeepL backend requires a DEEPL_API_KEY.")
        return DeepLTranslator(api_key=api_key)
    return GoogleFreeTranslator()


def _looks_like_skill_list(plain_text: str) -> bool:
    stripped = re.sub(r"<[^>]+>", "", plain_text).strip()
    if _SKILL_LIST_LABEL_RE.match(stripped):
        return True
    if any(sep in stripped for sep in (",", "/", "|", "•")) and len(stripped) <= 140:
        parts = [p.strip() for p in re.split(r"[,/|•]+", stripped) if p.strip()]
        if len(parts) >= 2 and all(len(p.split()) <= 4 for p in parts):
            return True
    return False


def _replace_outside_tags(
    text: str,
    pattern: re.Pattern[str],
    placeholders: list[tuple[str, bool, bool]],
) -> str:
    """Apply regex substitution only to plain-text chunks outside XML tags and existing placeholders."""
    chunks = _SEGMENT_SPLIT_RE.split(text)
    out: list[str] = []
    for idx_chunk, chunk in enumerate(chunks):
        if not chunk:
            continue
        if _SEGMENT_SPLIT_RE.fullmatch(chunk):
            out.append(chunk)
            continue

        def _repl(match: re.Match[str], full_chunk: str = chunk, c_idx: int = idx_chunk) -> str:
            start, end = match.span()
            prev_ch = full_chunk[start - 1] if start > 0 else (chunks[c_idx - 1][-1] if c_idx > 0 and chunks[c_idx - 1] else "")
            next_ch = full_chunk[end] if end < len(full_chunk) else (chunks[c_idx + 1][0] if c_idx + 1 < len(chunks) and chunks[c_idx + 1] else "")
            had_space_before = not prev_ch or prev_ch.isspace()
            had_space_after = not next_ch or next_ch.isspace()
            p_idx = len(placeholders)
            placeholders.append((match.group(0), had_space_before, had_space_after))
            return f"⟦{p_idx}⟧"

        out.append(pattern.sub(_repl, chunk))
    return "".join(out)


def _protect_entities(
    text: str,
    preserve_terms: list[str],
    preserve_tech_keywords: bool = True,
) -> tuple[str, list[tuple[str, bool, bool]]]:
    """Replace URLs, emails, user terms, and optional tech keywords with ⟦idx⟧ placeholders."""
    placeholders: list[tuple[str, bool, bool]] = []
    protected = _replace_outside_tags(text, _ENTITY_RE, placeholders)

    # User-supplied preserve terms (exact case or whole-word match, longest first)
    cleaned_terms = sorted({t.strip() for t in preserve_terms if t.strip()}, key=len, reverse=True)
    for term in cleaned_terms:
        pattern = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(term)}(?![A-Za-z0-9_])")
        protected = _replace_outside_tags(protected, pattern, placeholders)

    if preserve_tech_keywords:
        is_skill_ctx = _looks_like_skill_list(text)
        for term in _TECH_TERMS_ALWAYS:
            pattern = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(term)}(?![A-Za-z0-9_])", re.IGNORECASE)
            protected = _replace_outside_tags(protected, pattern, placeholders)
        for term in _TECH_TERMS_CAPITALIZED:
            pattern = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(term)}(?![A-Za-z0-9_])")
            protected = _replace_outside_tags(protected, pattern, placeholders)
        if is_skill_ctx:
            for term in _TECH_TERMS_SKILL_LIST:
                pattern = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(term)}(?![A-Za-z0-9_])")
                protected = _replace_outside_tags(protected, pattern, placeholders)

    return protected, placeholders


def _restore_entities(text: str, placeholders: list[tuple[str, bool, bool]]) -> str:
    for idx, (original, had_space_before, had_space_after) in enumerate(placeholders):
        pat = re.compile(rf"⟦\s*{idx}\s*⟧")

        def _repl(
            m: re.Match[str],
            val: str = original,
            sp_before: bool = had_space_before,
            sp_after: bool = had_space_after,
            src: str = text,
        ) -> str:
            pre = ""
            post = ""
            if sp_before and m.start() > 0 and src[m.start() - 1].isalnum():
                pre = " "
            if sp_after and m.end() < len(src) and src[m.end()].isalnum():
                post = " "
            return pre + val + post

        text = pat.sub(_repl, text)
    return text


def _has_translatable_words(protected_text: str) -> bool:
    """Return True if natural-language words remain outside placeholders, tags, digits, and punctuation."""
    stripped = re.sub(r"⟦\d+⟧|<[^>]+>", " ", protected_text)
    tokens = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ]+", stripped)
    return any(len(tok) >= 2 or tok.lower() in {"a", "i", "à", "y"} for tok in tokens)


def _flatten_unit_runs(unit: TranslatableUnit) -> tuple[str, SpanStyle | None, list[StyledRun]]:
    """Flatten unit lines into merged styled runs, stripping any leading bullet prefix cleanly."""
    raw_runs: list[StyledRun] = []
    for li, line in enumerate(unit.lines):
        if li > 0 and raw_runs:
            prev_txt = raw_runs[-1].text
            if prev_txt.endswith("-") and len(prev_txt) >= 2 and prev_txt[-2].isalpha():
                # Keep hyphenated break joined closely
                pass
            elif not prev_txt.endswith(" "):
                raw_runs[-1] = StyledRun(
                    text=prev_txt + " ",
                    style=raw_runs[-1].style,
                    bbox=raw_runs[-1].bbox,
                    origin=raw_runs[-1].origin,
                )
        raw_runs.extend(line.runs)

    if not raw_runs:
        return "", None, []

    bullet_prefix = unit.bullet_prefix
    bullet_style: SpanStyle | None = None
    if bullet_prefix:
        bullet_style = raw_runs[0].style
        first_txt = raw_runs[0].text
        if first_txt.startswith(bullet_prefix):
            trimmed = first_txt[len(bullet_prefix) :]
            if trimmed:
                raw_runs[0] = StyledRun(
                    text=trimmed,
                    style=raw_runs[0].style,
                    bbox=raw_runs[0].bbox,
                    origin=raw_runs[0].origin,
                )
            else:
                raw_runs = raw_runs[1:]

    # Coalesce adjacent runs sharing style bucket
    merged: list[StyledRun] = []
    for r in raw_runs:
        if not r.text:
            continue
        if merged and merged[-1].style.bucket_key() == r.style.bucket_key():
            merged[-1] = StyledRun(
                text=merged[-1].text + r.text,
                style=merged[-1].style,
                bbox=merged[-1].bbox,
                origin=merged[-1].origin,
            )
        else:
            merged.append(r)

    return bullet_prefix, bullet_style, merged


def _serialize_runs_for_translation(
    runs: list[StyledRun],
    dominant_style: SpanStyle,
) -> tuple[str, dict[str, SpanStyle]]:
    """Leave dominant style untagged for fluent translation; wrap secondary styles in <b> or <sN>."""
    if not runs:
        return "", {}
    dom_key = dominant_style.bucket_key()
    distinct_other: list[tuple[tuple, SpanStyle]] = []
    for r in runs:
        bk = r.style.bucket_key()
        if bk != dom_key and all(k != bk for k, _ in distinct_other):
            distinct_other.append((bk, r.style))

    if not distinct_other:
        return "".join(r.text for r in runs), {}

    tag_map: dict[str, SpanStyle] = {}
    key_to_tag: dict[tuple, str] = {}
    if len(distinct_other) == 1:
        tag_name = "b"
        key_to_tag[distinct_other[0][0]] = tag_name
        tag_map[tag_name] = distinct_other[0][1]
    else:
        for idx, (bk, st) in enumerate(distinct_other, start=1):
            tag_name = f"s{idx}"
            key_to_tag[bk] = tag_name
            tag_map[tag_name] = st

    parts: list[str] = []
    for r in runs:
        bk = r.style.bucket_key()
        if bk == dom_key:
            parts.append(r.text)
        else:
            tname = key_to_tag[bk]
            # Keep leading/trailing whitespace outside tags so machine translators handle word boundaries cleanly
            lead = r.text[: len(r.text) - len(r.text.lstrip())]
            trail = r.text[len(r.text.rstrip()) :]
            core = r.text.strip()
            if core:
                parts.append(f"{lead}<{tname}>{core}</{tname}>{trail}")
            else:
                parts.append(r.text)
    return "".join(parts), tag_map


def _parse_tagged_translation(
    translated: str,
    dominant_style: SpanStyle,
    tag_map: dict[str, SpanStyle],
) -> list[tuple[str, SpanStyle]]:
    """Parse translated string with optional <b> / <sN> tags back into (text, SpanStyle) runs."""
    cleaned = translated.replace("\u00a0", " ").replace("\u202f", " ")
    if not tag_map:
        stripped = _TAG_TOKEN_RE.sub("", cleaned)
        return [(stripped, dominant_style)] if stripped else []

    runs: list[tuple[str, SpanStyle]] = []
    stack: list[SpanStyle] = [dominant_style]
    pos = 0
    for m in _TAG_TOKEN_RE.finditer(cleaned):
        if m.start() > pos:
            seg = cleaned[pos : m.start()]
            if seg:
                runs.append((seg, stack[-1]))
        is_close = m.group(1) == "/"
        tag_name = m.group(2)
        if not is_close:
            stack.append(tag_map.get(tag_name, dominant_style))
        else:
            if len(stack) > 1:
                stack.pop()
        pos = m.end()

    if pos < len(cleaned):
        tail = cleaned[pos:]
        if tail:
            runs.append((tail, stack[-1]))

    # Merge adjacent identical styles
    coalesced: list[tuple[str, SpanStyle]] = []
    for txt, st in runs:
        if not txt:
            continue
        if coalesced and coalesced[-1][1].bucket_key() == st.bucket_key():
            coalesced[-1] = (coalesced[-1][0] + txt, coalesced[-1][1])
        else:
            coalesced.append((txt, st))
    return coalesced or [(_TAG_TOKEN_RE.sub("", cleaned), dominant_style)]


def translate_units(
    units: list[TranslatableUnit],
    config: TranslationConfig,
) -> str:
    """Translate all units in-place (populating `unit.translated_runs`). Returns detected source lang."""
    if not units:
        return config.source_lang if config.source_lang != "auto" else ("fr" if config.target_lang == "en" else "en")

    sample_corpus = "\n".join(u.raw_text for u in units[:40])
    source_lang = (
        detect_language(sample_corpus)
        if config.source_lang == "auto"
        else config.source_lang
    )

    # No-op if source already matches target
    if source_lang == config.target_lang:
        for u in units:
            bullet_prefix, bullet_style, runs = _flatten_unit_runs(u)
            result: list[tuple[str, SpanStyle]] = []
            if bullet_prefix and bullet_style:
                result.append((bullet_prefix, bullet_style))
            result.extend((r.text, r.style) for r in runs)
            u.translated_runs = result
        return source_lang

    prepared: list[tuple[TranslatableUnit, str, SpanStyle | None, SpanStyle, dict[str, SpanStyle], list[tuple[str, bool, bool]], bool, str]] = []
    payloads_to_translate: list[str] = []

    for u in units:
        bullet_prefix, bullet_style, runs = _flatten_unit_runs(u)
        dom_style = u.dominant_style
        tagged_text, tag_map = _serialize_runs_for_translation(runs, dom_style)
        protected_text, placeholders = _protect_entities(
            tagged_text,
            config.preserve_terms,
            preserve_tech_keywords=config.preserve_tech_keywords,
        )
        needs_translation = _has_translatable_words(protected_text)
        prepared.append((u, bullet_prefix, bullet_style, dom_style, tag_map, placeholders, needs_translation, protected_text))
        if needs_translation:
            payloads_to_translate.append(protected_text)

    translated_iter = iter(
        build_backend(config).translate_batch(
            payloads_to_translate,
            source_lang=source_lang,
            target_lang=config.target_lang,
            concise_mode=config.concise_mode,
        )
        if payloads_to_translate
        else []
    )

    for u, bullet_prefix, bullet_style, dom_style, tag_map, placeholders, needs_translation, protected_text in prepared:
        translated = next(translated_iter) if needs_translation else protected_text
        restored = _restore_entities(translated, placeholders)
        parsed_runs = _parse_tagged_translation(restored, dom_style, tag_map)
        final_runs: list[tuple[str, SpanStyle]] = []
        if bullet_prefix and bullet_style:
            final_runs.append((bullet_prefix, bullet_style))
        final_runs.extend(parsed_runs)
        u.translated_runs = final_runs

    return source_lang
