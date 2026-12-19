import hashlib
import html
import json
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

# Must match intern/co-op as a whole word (won't falsely match "internal")
INTERN_REGEX = re.compile(r"\b(intern|internship|co-?op)\b", re.IGNORECASE)

# Keep only relevant tech/product/data/engineering tracks
INCLUDE_REGEX = re.compile(
    r"\b(software|engineer|engineering|developer|swe|backend|frontend|full[- ]?stack|"
    r"product\s+manag|product\s+op|apm|product\s+strateg|data|analytics|analyst|"
    r"machine\s+learning|ml|ai|artificial\s+intelligence|security|cloud|devops|"
    r"infrastructure|mobile|ios|android|qa|automation|embedded|firmware|systems|"
    r"robotics|quant|research\s+intern|ux|ui)\b",
    re.IGNORECASE,
)

# Exclude MBA-only, PhD-only, or unrelated corporate roles
EXCLUDE_REGEX = re.compile(
    r"\b(mba|phd|postdoc|medical|nurse|nursing|clinical|legal|counsel|attorney|"
    r"tax|audit|accounting|finance|payroll|recruiter|recruiting|human\s+resources|"
    r"hr|facilities|public\s+relations|communications|sales|account\s+executive|"
    r"marketing|supply\s+chain|mechanical|civil|chemical|manufacturing)\b",
    re.IGNORECASE,
)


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
    """Return True if the job title is an undergrad-relevant Tech/PM/Data intern role."""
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


def main():
    print("1. Discovering company boards from public internship repos...")
    gh_disc, lv_disc, ab_disc = discover_boards_from_github()

    gh_slugs = sorted({s.lower() for s in SEED_GREENHOUSE} | {s.lower() for s in gh_disc})
    lv_slugs = sorted({s.lower() for s in SEED_LEVER} | {s.lower() for s in lv_disc})
    ab_slugs = sorted({s.lower() for s in SEED_ASHBY} | {s.lower() for s in ab_disc})

    print(
        f"2. Querying {len(gh_slugs)} Greenhouse + {len(lv_slugs)} Lever + "
        f"{len(ab_slugs)} Ashby boards in parallel..."
    )

    fetched = []
    # Check 12 company boards simultaneously instead of waiting one-by-one
    with ThreadPoolExecutor(max_workers=12) as pool:
        futures = (
            [pool.submit(fetch_greenhouse, s) for s in gh_slugs]
            + [pool.submit(fetch_lever, s) for s in lv_slugs]
            + [pool.submit(fetch_ashby, s) for s in ab_slugs]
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