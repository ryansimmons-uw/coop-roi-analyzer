import hashlib
import html
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from html.parser import HTMLParser
from pathlib import Path
import requests

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
POSTINGS_PATH = DATA_DIR / "postings.json"

TIMEOUT = 10

# Starter seed list of tech companies known to use Greenhouse, Lever, or Ashby
SEED_GREENHOUSE = [
    "stripe", "figma", "databricks", "discord", "cloudflare", "coinbase",
    "duolingo", "robinhood", "plaid", "brex", "airtable", "scaleai",
    "anthropic", "verkada", "samsara", "toast", "klaviyo", "hubspot",
    "dropbox", "pinterest", "reddit", "instacart", "doordash", "lyft",
    "chime", "affirm", "block", "gusto", "benchling", "gitlab",
    "hashicorp", "datadog", "mongodb", "cockroachlabs", "confluent",
    "asana", "amplitude", "mixpanel", "webflow", "lattice", "figma",
    "twitch", "roblox", "epicgames", "riotgames", "unity", "udemy",
    "coursera", "quizlet", "strava", "spotify", "etsy", "wayfair",
]

SEED_LEVER = [
    "palantir", "plaid", "netflix", "matchgroup", "niantic", "zoox",
    "appliedintuition", "shieldai", "anduril", "welocalize", "wealthsimple",
    "1password", "koho", "ada", "tailscale", "certik", "kraken",
]

SEED_ASHBY = [
    "ramp", "notion", "linear", "retool", "sentry", "posthog",
    "vercel", "openai", "perplexity", "cohere", "cursor", "runwayml",
    "modal", "replit", "supabase", "elevenlabs", "harvey", "vanta",
]

# Public GitHub internship repos to auto-discover additional company boards
GITHUB_INTERN_READMES = [
    "https://raw.githubusercontent.com/SimplifyJobs/Summer2027-Internships/dev/README.md",
    "https://raw.githubusercontent.com/SimplifyJobs/Summer2026-Internships/dev/README.md",
    "https://raw.githubusercontent.com/vanshb03/Summer2027-Internships/dev/README.md",
    "https://raw.githubusercontent.com/vanshb03/Summer2026-Internships/dev/README.md",
]

# Targeted Serper.dev queries to discover non-SWE / Waterloo-relevant company boards
SERPER_QUERIES = [
    # Canadian / Waterloo co-op hubs
    'site:boards.greenhouse.io ("co-op" OR "intern") ("waterloo" OR "toronto" OR "ontario" OR "canada")',
    'site:jobs.lever.co ("co-op" OR "intern") ("toronto" OR "waterloo" OR "canada")',
    'site:jobs.ashbyhq.com ("co-op" OR "intern") ("toronto" OR "waterloo" OR "canada")',
    'site:jobs.smartrecruiters.com ("co-op" OR "intern") ("toronto" OR "waterloo" OR "canada")',
    # MGTE roles
    'site:boards.greenhouse.io ("intern" OR "co-op") ("business analyst" OR "business systems analyst" OR "systems analyst")',
    'site:boards.greenhouse.io ("intern" OR "co-op") ("supply chain" OR "logistics" OR "operations analyst" OR "manufacturing")',
    'site:boards.greenhouse.io ("intern" OR "co-op") ("project coordinator" OR "implementation" OR "solutions engineer" OR "consultant")',
    'site:jobs.lever.co ("intern" OR "co-op") ("business analyst" OR "supply chain" OR "operations" OR "solutions engineer")',
    'site:jobs.ashbyhq.com ("intern" OR "co-op") ("operations" OR "business analyst" OR "solutions engineer" OR "implementation")',
    'site:jobs.smartrecruiters.com ("intern" OR "co-op") ("supply chain" OR "business analyst" OR "operations" OR "project")',
    # 1st/2nd-year Eng & CS stepping stones
    'site:boards.greenhouse.io ("intern" OR "co-op") ("qa" OR "test engineer" OR "it support" OR "technical writer")',
    'site:boards.greenhouse.io ("intern" OR "co-op") ("mechanical" OR "hardware" OR "embedded" OR "controls" OR "validation")',
    'site:jobs.lever.co ("intern" OR "co-op") ("qa" OR "hardware" OR "mechanical" OR "embedded" OR "it support")',
    # Waterloo Math roles (Actuarial, Risk, Quant, Financial, Audit/Tax)
    'site:boards.greenhouse.io ("intern" OR "co-op") ("actuarial" OR "risk analyst" OR "financial analyst" OR "quantitative")',
    'site:jobs.smartrecruiters.com ("intern" OR "co-op") ("actuarial" OR "risk" OR "financial analyst" OR "audit" OR "qa")',
]

# Must match intern/co-op as a whole word (won't falsely match "internal")
INTERN_REGEX = re.compile(
    r"\b(intern|interns|internship|internships|co[\s-]?op|summer\s+analyst|summer\s+student)\b",
    re.IGNORECASE,
)

# Keep relevant tech/product/data/engineering + Waterloo MGTE/Math/1st-2nd year tracks
INCLUDE_REGEX = re.compile(
    r"\b("
    r"software|engineer|engineering|developer|swe|backend|frontend|full[- ]?stack|"
    r"product\s+manag|product\s+op|apm|product\s+strateg|data|analytics|analyst|"
    r"machine\s+learning|ml|ai|artificial\s+intelligence|security|cloud|devops|"
    r"infrastructure|mobile|ios|android|qa|automation|embedded|firmware|systems|"
    r"robotics|quant|quantitative|research\s+intern|ux|ui|"
    # MGTE & Waterloo Engineering
    r"business\s+(?:systems\s+)?analyst|systems\s+analyst|supply\s+chain|logistics|"
    r"procurement|operations|bizops|project\s+coordinator|program\s+coordinator|"
    r"process\s+improvement|manufacturing|solutions\s+engineer|implementation|"
    r"consultant|consulting|test\s+engineer|sdet|quality\s+assurance|"
    r"it\s+support|technical\s+support|system\s+admin|sysadmin|network|"
    r"web\s+develop|hardware|mechanical|cad|controls|validation|civil|chemical|"
    # Waterloo Math & CS
    r"technical\s+writer|actuarial|risk|statistic|biostatistic|"
    r"financial|capital\s+markets|investment|operations\s+research|"
    r"accounting|audit|tax"
    r")\b",
    re.IGNORECASE,
)

# Exclude MBA-only, PhD-only, or unrelated corporate roles
EXCLUDE_REGEX = re.compile(
    r"\b(mba|phd|postdoc|medical|nurse|nursing|clinical|legal|counsel|attorney|"
    r"payroll|recruiter|recruiting|human\s+resources|"
    r"hr|facilities|public\s+relations|communications|sales(?!\s+engineer)|account\s+executive|"
    r"marketing)\b",
    re.IGNORECASE,
)


def _load_serper_api_key() -> str:
    key = os.getenv("SERPER_API_KEY", "").strip()
    if key:
        return key
    env_path = BASE_DIR / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("SERPER_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


class _HTMLStripper(HTMLParser):
    """Lightweight HTML-to-plain-text converter using Python's standard library."""
    def __init__(self):
        super().__init__()
        self.parts = []

    def handle_data(self, data: str):
        self.parts.append(data)

    def handle_starttag(self, tag: str, attrs):
        if tag in ("p", "br", "li", "h1", "h2", "h3", "h4", "div"):
            self.parts.append("\n")


def clean_html(raw_html: str) -> str:
    """Unescape HTML entities (like &lt;p&gt;) and strip tags into clean text."""
    if not raw_html:
        return ""
    unescaped = html.unescape(raw_html)
    stripper = _HTMLStripper()
    stripper.feed(unescaped)
    text = "".join(stripper.parts)
    # Collapse excessive blank lines/spaces
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return "\n".join(lines)


def is_relevant_intern_title(title: str) -> bool:
    """Return True if the job title is an undergrad-relevant intern/co-op role."""
    if not INTERN_REGEX.search(title):
        return False
    if EXCLUDE_REGEX.search(title):
        return False
    return bool(INCLUDE_REGEX.search(title))


def make_hash(company: str, title: str, text: str) -> str:
    normalized = " ".join(f"{company} {title} {text}".lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def discover_boards_from_github() -> tuple[set[str], set[str], set[str]]:
    """Scan public GitHub internship READMEs for Greenhouse, Lever, and Ashby slugs."""
    gh, lv, ab = set(), set(), set()

    for url in GITHUB_INTERN_READMES:
        try:
            res = requests.get(url, timeout=6)
            if res.status_code != 200:
                continue
            text = res.text
            gh.update(re.findall(r"(?:boards|job-boards)\.greenhouse\.io/([a-zA-Z0-9_-]+)", text))
            lv.update(re.findall(r"jobs\.lever\.co/([a-zA-Z0-9_-]+)", text))
            ab.update(re.findall(r"jobs\.ashbyhq\.com/([a-zA-Z0-9_-]+)", text))
        except Exception:
            continue

    return gh, lv, ab


def discover_boards_from_serper() -> tuple[set[str], set[str], set[str], set[str]]:
    """Use Serper.dev search queries to discover ATS company slugs for Waterloo roles."""
    gh, lv, ab, sr = set(), set(), set(), set()
    api_key = _load_serper_api_key()
    if not api_key:
        print("   (SERPER_API_KEY not set — skipping Serper discovery)")
        return gh, lv, ab, sr

    headers = {"X-API-KEY": api_key, "Content-Type": "application/json"}
    for query in SERPER_QUERIES:
        try:
            res = requests.post(
                "https://google.serper.dev/search",
                headers=headers,
                json={"q": query, "num": 50},
                timeout=TIMEOUT,
            )
            if res.status_code == 400:
                res = requests.post(
                    "https://google.serper.dev/search",
                    headers=headers,
                    json={"q": query, "num": 10},
                    timeout=TIMEOUT,
                )
            if res.status_code != 200:
                print(f"   Serper error {res.status_code}: {res.text[:200]}")
                continue
            for item in res.json().get("organic", []):
                link = item.get("link", "")
                gh.update(re.findall(r"(?:boards|job-boards)\.greenhouse\.io/([a-zA-Z0-9_-]+)", link))
                lv.update(re.findall(r"jobs\.lever\.co/([a-zA-Z0-9_-]+)", link))
                ab.update(re.findall(r"jobs\.ashbyhq\.com/([a-zA-Z0-9_-]+)", link))
                sr.update(re.findall(r"jobs\.smartrecruiters\.com/([a-zA-Z0-9_-]+)", link))
        except Exception as e:
            print(f"   Serper exception: {e}")
            continue

    print(f"   Serper discovered: {len(gh)} GH, {len(lv)} LV, {len(ab)} AB, {len(sr)} SR")
    return gh, lv, ab, sr


def fetch_greenhouse(slug: str) -> list[dict]:
    url = f"https://boards-api.greenhouse.io/v1/boards/{slug}/jobs?content=true"
    results = []
    try:
        res = requests.get(url, timeout=TIMEOUT)
        if res.status_code != 200:
            return []
        jobs = res.json().get("jobs", [])
        company = slug.replace("-", " ").title()
        for job in jobs:
            title = job.get("title", "")
            if not is_relevant_intern_title(title):
                continue
            text = clean_html(job.get("content", ""))
            if len(text) < 150:
                continue
            results.append({
                "id": f"gh_{slug}_{job.get('id')}",
                "company": company,
                "title": title,
                "text": text,
            })
    except Exception:
        pass
    return results


def fetch_lever(slug: str) -> list[dict]:
    url = f"https://api.lever.co/v0/postings/{slug}"
    results = []
    try:
        res = requests.get(url, timeout=TIMEOUT)
        if res.status_code != 200:
            return []
        jobs = res.json()
        if not isinstance(jobs, list):
            return []
        company = slug.replace("-", " ").title()
        for job in jobs:
            title = job.get("text", "")
            if not is_relevant_intern_title(title):
                continue
            parts = [job.get("descriptionPlain", "")]
            for lst in job.get("lists", []):
                parts.append(lst.get("text", ""))
                parts.append(clean_html(lst.get("content", "")))
            parts.append(job.get("additionalPlain", ""))
            text = "\n".join(p.strip() for p in parts if p and p.strip())
            if len(text) < 150:
                continue
            results.append({
                "id": f"lv_{slug}_{job.get('id')}",
                "company": company,
                "title": title,
                "text": text,
            })
    except Exception:
        pass
    return results


def fetch_ashby(slug: str) -> list[dict]:
    url = f"https://api.ashbyhq.com/posting-api/job-board/{slug}"
    results = []
    try:
        res = requests.get(url, timeout=TIMEOUT)
        if res.status_code != 200:
            return []
        jobs = res.json().get("jobs", [])
        company = slug.replace("-", " ").title()
        for job in jobs:
            title = job.get("title", "")
            if not is_relevant_intern_title(title):
                continue
            text = job.get("descriptionPlain") or clean_html(job.get("descriptionHtml", ""))
            if len(text) < 150:
                continue
            results.append({
                "id": f"ab_{slug}_{job.get('id')}",
                "company": company,
                "title": title,
                "text": text,
            })
    except Exception:
        pass
    return results


def fetch_smartrecruiters(slug: str) -> list[dict]:
    list_url = f"https://api.smartrecruiters.com/v1/companies/{slug}/postings?limit=100"
    results = []
    try:
        res = requests.get(list_url, timeout=TIMEOUT)
        if res.status_code != 200:
            return []
        jobs = res.json().get("content", [])
        for job in jobs:
            title = job.get("name", "")
            if not is_relevant_intern_title(title):
                continue
            job_id = job.get("id")
            d_res = requests.get(
                f"https://api.smartrecruiters.com/v1/companies/{slug}/postings/{job_id}",
                timeout=TIMEOUT,
            )
            if d_res.status_code != 200:
                continue
            sections = d_res.json().get("jobAd", {}).get("sections", {})
            parts = [clean_html(sec.get("text", "")) for sec in sections.values() if isinstance(sec, dict)]
            text = "\n".join(p for p in parts if p)
            if len(text) < 150:
                continue
            company = job.get("company", {}).get("name") or slug
            results.append({
                "id": f"sr_{slug.lower()}_{job_id}",
                "company": company,
                "title": title,
                "text": text,
            })
    except Exception:
        pass
    return results


def main():
    print("1. Discovering company boards from GitHub + Serper.dev...")
    gh_disc, lv_disc, ab_disc = discover_boards_from_github()
    gh_srp, lv_srp, ab_srp, sr_srp = discover_boards_from_serper()

    gh_slugs = sorted({s.lower() for s in SEED_GREENHOUSE} | {s.lower() for s in gh_disc} | {s.lower() for s in gh_srp})
    lv_slugs = sorted({s.lower() for s in SEED_LEVER} | {s.lower() for s in lv_disc} | {s.lower() for s in lv_srp})
    ab_slugs = sorted({s.lower() for s in SEED_ASHBY} | {s.lower() for s in ab_disc} | {s.lower() for s in ab_srp})
    # Preserve original casing for SmartRecruiters slugs while deduplicating case-insensitively
    sr_slugs = list({s.lower(): s for s in sr_srp}.values())

    print(
        f"2. Querying {len(gh_slugs)} Greenhouse + {len(lv_slugs)} Lever + "
        f"{len(ab_slugs)} Ashby + {len(sr_slugs)} SmartRecruiters boards in parallel..."
    )

    fetched = []
    # Check 12 company boards simultaneously instead of waiting one-by-one
    with ThreadPoolExecutor(max_workers=12) as pool:
        futures = (
            [pool.submit(fetch_greenhouse, s) for s in gh_slugs]
            + [pool.submit(fetch_lever, s) for s in lv_slugs]
            + [pool.submit(fetch_ashby, s) for s in ab_slugs]
            + [pool.submit(fetch_smartrecruiters, s) for s in sr_slugs]
        )
        for fut in as_completed(futures):
            fetched.extend(fut.result())

    print(f"3. Fetched {len(fetched)} raw intern/co-op postings.")

    # Load existing postings.json (if any) and merge without duplicates
    existing = []
    if POSTINGS_PATH.exists():
        with open(POSTINGS_PATH, "r", encoding="utf-8") as f:
            existing = json.load(f)

    seen_hashes = {
        make_hash(p.get("company", "Unknown"), p["title"], p["text"])
        for p in existing
    }

    added = 0
    for p in fetched:
        h = make_hash(p["company"], p["title"], p["text"])
        if h not in seen_hashes:
            seen_hashes.add(h)
            existing.append(p)
            added += 1

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(POSTINGS_PATH, "w", encoding="utf-8") as f:
        json.dump(existing, f, indent=2, ensure_ascii=False)

    print(f"Done! Added {added} brand-new postings -> Total in postings.json: {len(existing)}")


if __name__ == "__main__":
    main()