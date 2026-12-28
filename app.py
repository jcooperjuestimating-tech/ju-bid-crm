import re
import time
from urllib.parse import urlparse
import pandas as pd
import requests
import streamlit as st
from google import genai
from google.genai import errors as genai_errors
from pydantic import BaseModel

st.set_page_config(page_title="JU Bid Intel CRM", layout="wide")
st.title("🏗️ JU Bid Intel CRM")

CSI_DIVISIONS = {
    "01": "General Requirements",
    "02": "Existing Conditions",
    "03": "Concrete",
    "04": "Masonry",
    "05": "Metals",
    "06": "Wood, Plastics & Composites",
    "07": "Thermal & Moisture Protection",
    "08": "Openings",
    "09": "Finishes",
    "09-PAINT": "Commercial Painting",
    "10": "Specialties",
    "11": "Equipment",
    "12": "Furnishings",
    "13": "Special Construction",
    "14": "Conveying Equipment",
    "21": "Fire Suppression",
    "22": "Plumbing",
    "23": "HVAC",
    "26": "Electrical",
    "27": "Communications",
    "28": "Electronic Safety & Security",
    "31": "Earthwork",
    "32": "Exterior Improvements",
    "33": "Utilities",
}

CSI_CONTRACTOR_TERMS = {
    "09-PAINT": "commercial painting contractor OR industrial painters",
    "26": "electrical contractor OR electrical subcontractors",
    "27": "low voltage contractor OR telecommunications cabling contractor",
}

PLATFORM_DOMAINS = {
    "SAM.gov": "sam.gov",
    "BidNet": "bidnetdirect.com",
    "PlanetBids": "planetbids.com",
    "CIVCAST": "civcastusa.com",
    "Procore Network": "network.procore.com",
    "PlanHub": "planhub.com",
    "BuildingConnected": "buildingconnected.com",
    "ConstructConnect": "constructconnect.com",
    "Dodge": "construction.com",
    "VendorLine": "vendorline.com",
    "Bonfire": "bonfirehub.com",
    "BidX": "bidx.com",
    "AGC Chapters": "agc.org",
    "ABC Chapters": "abc.org",
}

MONTH_OPTIONS = [
    "Any",
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]

YEAR_OPTIONS = ["Any", "2025", "2026", "2027"]

BLOCKED_DOMAINS = (
    "linkedin.com/jobs",
    "indeed.com",
    "applicantpro.com",
    "ziprecruiter.com",
    "glassdoor.com",
    "monster.com",
    "highergov.com",
    "awardmatcher.com",
    "fundz.net",
    "rocketreach.co",
)

EMAIL_REGEX = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_REGEX = re.compile(r"(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}")


class BidRecord(BaseModel):
    record_type: str = "plan_holder"
    entity_type: str = "contractor"
    company_name: str
    contact_name: str | None = None
    contact_title: str | None = None
    person_role: str | None = None
    phone: str | None = None
    email: str | None = None
    website: str | None = None
    city: str | None = None
    state: str | None = None
    zip_code: str | None = None
    csi_division_code: str | None = None
    project_name: str | None = None
    bid_date: str | None = None
    awarded_contractor: str | None = None
    award_amount: str | None = None
    bidding_status: str = "unknown"
    source_url: str = ""


class ExtractionBatch(BaseModel):
    records: list[BidRecord]


class PeopleBatch(BaseModel):
    people: list[BidRecord]


def is_empty(val) -> bool:
    if val is None:
        return True
    if isinstance(val, float) and pd.isna(val):
        return True
    s = str(val).strip().lower()
    return s in ("", "none", "nan", "null")


def clean_str(val) -> str | None:
    if is_empty(val):
        return None
    return str(val).strip()


def normalize_phone(phone) -> str | None:
    raw = clean_str(phone)
    if not raw:
        return None
    digits = re.sub(r"\D", "", raw)
    if len(digits) == 11 and digits.startswith("1"):
        digits = digits[1:]
    if len(digits) == 10:
        return f"{digits[:3]}-{digits[3:6]}-{digits[6:]}"
    return raw


def classify_scale(reviews: int | None) -> str:
    if reviews is None:
        return "Unknown"
    if reviews <= 20:
        return "Small"
    if reviews <= 100:
        return "Normal"
    return "Large"


def is_blocked_url(url) -> bool:
    raw = clean_str(url)
    if not raw:
        return False
    low = raw.lower()
    return any(bad in low for bad in BLOCKED_DOMAINS)


def extract_domain(url_or_email) -> str:
    raw = clean_str(url_or_email)
    if not raw:
        return ""
    if "@" in raw and "://" not in raw and "/" not in raw:
        return raw.split("@", 1)[1].lower()
    val = raw if raw.startswith(("http://", "https://")) else "https://" + raw
    try:
        host = (urlparse(val).netloc or "").lower()
    except Exception:
        return ""
    return host[4:] if host.startswith("www.") else host


def looks_like_non_bidder(row: dict) -> bool:
    entity = (clean_str(row.get("entity_type")) or "").lower()
    if entity in ("agency", "government", "supplier_manufacturer", "aggregator_portal", "job_board"):
        return True
    company = (clean_str(row.get("company_name")) or "").lower()
    url = (clean_str(row.get("source_url")) or "").lower()
    if any(d in url for d in BLOCKED_DOMAINS):
        return True
    bad_company_tokens = (
        "department of ",
        "city of ",
        "county of ",
        "school district",
        "military department",
        "authority",
        "instruments corp",
        "supply house",
        "hardware store",
    )
    return any(tok in company for tok in bad_company_tokens)


def serper_search(serper_key: str, query: str, page: int = 1, num: int = 10) -> list[dict]:
    if not serper_key or not query.strip():
        return []
    try:
        resp = requests.post(
            "https://google.serper.dev/search",
            headers={"X-API-KEY": serper_key, "Content-Type": "application/json"},
            json={"q": query, "num": num, "page": page},
            timeout=25,
        )
        if resp.status_code != 200:
            st.warning(f"Serper {resp.status_code}: {resp.text[:140]}")
            return []
        return resp.json().get("organic", [])
    except Exception as e:
        st.warning(f"Search failed: {str(e)[:140]}")
        return []


def crawl_domain_contacts(base_url, max_chars: int = 3500) -> dict:
    result = {"emails": [], "phones": [], "text": ""}
    raw = clean_str(base_url)
    if not raw or is_blocked_url(raw):
        return result
    url = raw if raw.startswith(("http://", "https://")) else "https://" + raw
    parsed = urlparse(url)
    if not parsed.netloc:
        return result

    headers = {"User-Agent": "Mozilla/5.0 (compatible; JUBidIntelBot/3.1)"}
    root = f"{parsed.scheme}://{parsed.netloc}"
    paths = [
        parsed.path or "/",
        "/contact",
        "/contact-us",
        "/about",
        "/team",
        "/leadership",
        "/estimating",
    ]
    seen_paths = set()
    emails, phones, snippets = [], [], []

    for path in paths:
        if path in seen_paths:
            continue
        seen_paths.add(path)
        target = url if path == (parsed.path or "/") else root + path
        try:
            r = requests.get(target, headers=headers, timeout=7)
            if r.status_code != 200:
                continue
            html = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", r.text, flags=re.S | re.I)
            found_emails = [
                e.lower()
                for e in EMAIL_REGEX.findall(html)
                if not e.lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".svg", ".css", ".js"))
            ]
            found_phones = [normalize_phone(p) for p in PHONE_REGEX.findall(html)]
            emails.extend([e for e in found_emails if e])
            phones.extend([p for p in found_phones if p])
            plain = re.sub(r"<[^>]+>", " ", html)
            plain = re.sub(r"\s+", " ", plain).strip()
            if plain:
                snippets.append(f"[{path}] {plain[:900]}")
        except Exception:
            continue

    result["emails"] = list(dict.fromkeys(emails))[:10]
    result["phones"] = list(dict.fromkeys(phones))[:10]
    result["text"] = "\n".join(snippets)[:max_chars]
    return result


def lookup_gmb_contact(serper_key: str, company, city, state) -> dict:
    comp = clean_str(company)
    if not serper_key or not comp:
        return {}
    loc_str = ", ".join([x for x in (clean_str(city), clean_str(state)) if x])
    query = f"{comp} {loc_str}".strip()
    headers = {"X-API-KEY": serper_key, "Content-Type": "application/json"}

    for endpoint in ("https://google.serper.dev/maps", "https://google.serper.dev/places"):
        try:
            resp = requests.post(endpoint, headers=headers, json={"q": query}, timeout=15)
            if resp.status_code != 200:
                continue
            data = resp.json()
            items = data.get("places") or data.get("organic") or []
            if not items:
                continue
            top = items[0]
            phone = normalize_phone(top.get("phoneNumber") or top.get("phone"))
            reviews_raw = top.get("ratingCount") or top.get("reviews")
            reviews = (
                int(re.sub(r"\D", "", str(reviews_raw)))
                if reviews_raw is not None and re.search(r"\d", str(reviews_raw))
                else None
            )
            return {
                "gmb_phone": phone,
                "gmb_website": clean_str(top.get("website")),
                "gmb_address": clean_str(top.get("address")),
                "gmb_rating": top.get("rating"),
                "gmb_reviews": reviews,
                "business_scale": classify_scale(reviews),
            }
        except Exception:
            continue
    return {}


def call_gemini_with_retry(
    client: genai.Client,
    model_name: str,
    prompt: str,
    schema,
    retries: int = 4,
):
    for attempt in range(retries):
        try:
            res = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config={
                    "response_mime_type": "application/json",
                    "response_schema": schema,
                    "temperature": 0.1,
                },
            )
            return schema.model_validate_json(res.text)
        except genai_errors.APIError as e:
            msg = str(e)
            code = getattr(e, "code", None)
            transient = code in (429, 500, 503, 504) or any(
                k in msg for k in ("429", "500", "503", "504", "UNAVAILABLE", "overloaded")
            )
            if transient and attempt < retries - 1:
                time.sleep(min(2 ** (attempt + 1), 16))
                continue
            st.warning(f"Gemini skipped a batch ({msg[:180]})")
            return None
        except Exception as e:
            st.warning(f"Batch parse skipped: {str(e)[:160]}")
            return None
    return None


def extract_batch_with_retry(
    client: genai.Client,
    model_name: str,
    sources: list[dict],
    record_types: list[str],
    date_hint: str,
    csi_hint: str,
    strict_bidders: bool,
) -> list[BidRecord]:
    payload = "\n\n---\n\n".join(
        f"URL: {s.get('link', '')}\nTitle: {s.get('title', '')}\nContent: {s.get('text', '')}"
        for s in sources
    )
    types_str = ", ".join(record_types) if record_types else "plan_holder, awarded, bid_tab"
    bidder_rule = (
        "ONLY return real construction contractors, subcontractors, plan holders, bidders, or awarded firms "
        f"relevant to CSI {csi_hint}. Label entity_type accurately (contractor, subcontractor, plan_holder, "
        "awarded_bidder, agency, supplier_manufacturer, aggregator_portal, job_board)."
        if strict_bidders
        else f"Extract construction bid records relevant to CSI {csi_hint}."
    )
    prompt = (
        f"You are a construction bid-intelligence extractor for JU Estimating. "
        f"Record types: {types_str}. Bid window: {date_hint}. {bidder_rule} "
        "Emit separate BidRecord rows for distinct bidders, plan holders, awardees, or decision-makers.\n\n"
        f"{payload}"
    )
    batch = call_gemini_with_retry(client, model_name, prompt, ExtractionBatch)
    return batch.records if batch else []


def extract_people_from_sources(
    client: genai.Client,
    model_name: str,
    company: str,
    domain: str,
    project: str | None,
    sources: list[dict],
) -> list[BidRecord]:
    payload = "\n\n---\n\n".join(
        f"URL: {s.get('link', '')}\nTitle: {s.get('title', '')}\nContent: {s.get('text', '')}"
        for s in sources
    )
    prompt = (
        f"Find decision-makers and bid contacts for contractor '{company}' (domain: '{domain}', project: '{project or ''}'). "
        "Prioritize Owner, President, CEO, Chief Estimator, Preconstruction Manager, Project Manager, Bid Manager, "
        "and Plan Holder contacts. Include direct email and phone if present.\n\n"
        f"{payload}"
    )
    batch = call_gemini_with_retry(client, model_name, prompt, PeopleBatch)
    return batch.people if batch else []


def merge_records(existing_df: pd.DataFrame, new_rows: list[dict]) -> pd.DataFrame:
    if not new_rows:
        return existing_df
    df_new = pd.DataFrame(new_rows)
    cols = [
        "record_type",
        "entity_type",
        "company_name",
        "contact_name",
        "contact_title",
        "person_role",
        "phone",
        "email",
        "website",
        "city",
        "state",
        "zip_code",
        "csi_division_code",
        "project_name",
        "bid_date",
        "awarded_contractor",
        "award_amount",
        "bidding_status",
        "source_url",
        "phone_source",
        "email_source",
        "gmb_rating",
        "gmb_reviews",
        "business_scale",
    ]
    for col in cols:
        if col not in df_new.columns:
            df_new[col] = None
    combined = pd.concat([existing_df, df_new], ignore_index=True) if not existing_df.empty else df_new
    combined["phone"] = combined["phone"].apply(normalize_phone)
    combined = combined.drop_duplicates(
        subset=["company_name", "contact_name", "email", "project_name", "record_type"],
        keep="first",
    )
    return combined.reset_index(drop=True)


# --- Sidebar Controls ---
st.sidebar.header("1. Platforms & Bidder Focus")
search_mode = st.sidebar.radio(
    "Search Mode",
    options=["All Public Web", "Specific Platforms", "Custom Domains Only"],
    index=0,
)
selected_platforms = st.sidebar.multiselect(
    "Bidding Platforms",
    options=list(PLATFORM_DOMAINS.keys()),
    default=["BidNet", "PlanetBids", "CIVCAST", "PlanHub", "Procore Network"],
)
custom_domains_raw = st.sidebar.text_input(
    "Custom site: domains (comma-separated)",
    placeholder="txdot.gov, houstonbidding.com",
)
record_types = st.sidebar.multiselect(
    "Record Types",
    options=["plan_holder", "awarded", "bid_tab", "subcontractor_roster", "rfp_notice"],
    default=["plan_holder", "awarded", "bid_tab", "subcontractor_roster"],
)
strict_bidders_only = st.sidebar.checkbox(
    "Strict Real Bidders Only (hide agencies, stores & aggregators)",
    value=True,
)

st.sidebar.header("2. CSI, Territory & Bid Dates")
selected_csi = st.sidebar.multiselect(
    "CSI Divisions",
    options=list(CSI_DIVISIONS.keys()),
    format_func=lambda k: f"Div {k} - {CSI_DIVISIONS[k]}",
    default=["26", "27", "09-PAINT"],
)
states_input = st.sidebar.text_input("States", "TX, CA, FL, GA, NY")
cities_input = st.sidebar.text_input("Cities", "Houston, Atlanta, Dallas")
zips_input = st.sidebar.text_input("ZIP Codes (optional)", "")

d1, d2 = st.sidebar.columns(2)
bid_month = d1.selectbox("Bid Month", MONTH_OPTIONS, index=0)
bid_year = d2.selectbox("Bid Year", YEAR_OPTIONS, index=0)

st.sidebar.header("3. Scraper & Enrichment Limits")
target_records = st.sidebar.number_input("Target Records (0 = no cap)", 0, 10000, 200, step=50)
pages_per_query = st.sidebar.slider("Pages per Query", 1, 5, 2)
batch_size = st.sidebar.slider("Sources per Gemini Batch", 2, 10, 5)
fetch_full_pages = st.sidebar.checkbox("Crawl pages + /contact & /team", value=True)
auto_gmb_on_scan = st.sidebar.checkbox("Auto GMB fallback for missing phones", value=True)
max_enrichment_calls = st.sidebar.slider("Max Enrichment Lookups / Action", 5, 300, 60, step=10)
model_name = st.sidebar.selectbox(
    "Gemini Model",
    options=["gemini-3.5-flash-lite", "gemini-helium", "gemini-3.8-flash", "gemini-2.5-flash-lite"],
    index=0,
)

run_scan = st.sidebar.button("🚀 Run Advanced Bid Scan", type="primary", use_container_width=True)

if "leads_df" not in st.session_state:
    st.session_state.leads_df = pd.DataFrame()

# --- Direct Paste / Upload ---
with st.expander("📋 Direct Paste / Upload Plan Holders, Bid Tabs, or CSV Exports"):
    pasted_text = st.text_area("Paste bidder rosters, award sheets, or emails", height=110)
    uploaded_file = st.file_uploader("Upload .txt / .csv / .html export", type=["txt", "csv", "html"])
    if st.button("Extract Uploaded / Pasted Data"):
        gemini_key = st.secrets.get("GEMINI_API_KEY", "")
        chunks = []
        if pasted_text.strip():
            chunks.append({"title": "Manual Paste", "link": "manual://paste", "text": pasted_text[:12000]})
        if uploaded_file is not None:
            raw = uploaded_file.read().decode("utf-8", errors="ignore")
            for i in range(0, len(raw), 8000):
                chunks.append(
                    {"title": uploaded_file.name, "link": "upload://file", "text": raw[i : i + 8000]}
                )
        if gemini_key and chunks:
            client = genai.Client(api_key=gemini_key)
            date_hint = f"{bid_month} {bid_year}".strip()
            csi_hint = ", ".join(f"{c} ({CSI_DIVISIONS.get(c, c)})" for c in selected_csi) or "All CSI"
            extracted = extract_batch_with_retry(
                client, model_name, chunks, record_types, date_hint, csi_hint, strict_bidders_only
            )
            new_rows = [r.model_dump() for r in extracted]
            st.session_state.leads_df = merge_records(st.session_state.leads_df, new_rows)
            st.success(f"Added {len(new_rows)} records.")

# --- Main Scan ---
if run_scan:
    serper_key = st.secrets.get("SERPER_API_KEY", "")
    gemini_key = st.secrets.get("GEMINI_API_KEY", "")
    if not serper_key or not gemini_key:
        st.error("Set SERPER_API_KEY and GEMINI_API_KEY in Streamlit Secrets.")
    else:
        client = genai.Client(api_key=gemini_key)
        cities = [c.strip() for c in cities_input.split(",") if c.strip()]
        states = [s.strip().upper() for s in states_input.split(",") if s.strip()]
        zips = [z.strip() for z in zips_input.split(",") if z.strip()]
        locations = cities or states or ["US"]
        csi_codes = selected_csi or ["26"]

        domains = []
        if search_mode == "Specific Platforms":
            domains = [PLATFORM_DOMAINS[p] for p in selected_platforms if p in PLATFORM_DOMAINS]
        elif search_mode == "Custom Domains Only":
            domains = [
                d.strip().replace("https://", "").replace("http://", "").strip("/")
                for d in custom_domains_raw.split(",")
                if d.strip()
            ]

        site_clauses = domains or [None]
        type_terms = " OR ".join(f'"{t.replace("_", " ")}"' for t in record_types) or '"plan holders" OR "awarded"'
        date_parts = []
        if bid_month != "Any":
            date_parts.append(f'"{bid_month}"')
        if bid_year != "Any":
            date_parts.append(f'"{bid_year}"')
        date_query = " ".join(date_parts)
        date_hint = f"{bid_month} {bid_year}"

        rows = st.session_state.leads_df.to_dict("records") if not st.session_state.leads_df.empty else []
        progress = st.progress(0)
        status = st.empty()

        combos = [
            (loc, csi, dom, page)
            for loc in locations
            for csi in csi_codes
            for dom in site_clauses
            for page in range(1, pages_per_query + 1)
        ]
        total = max(len(combos), 1)
        gmb_used = 0

        for idx, (loc, csi, dom, page) in enumerate(combos, start=1):
            if target_records > 0 and len(rows) >= target_records:
                break
            csi_label = CSI_DIVISIONS.get(csi, csi)
            trade_query = CSI_CONTRACTOR_TERMS.get(csi, f'"{csi_label} contractor"')
            status.info(f"Scanning {loc} • Div {csi} ({csi_label}) • {dom or 'Web'} (p.{page}) — {len(rows)} records")

            site_prefix = f"site:{dom} " if dom else ""
            neg_terms = "-jobs -careers -highergov -awardmatcher -fundz -rocketreach"
            query = f"{site_prefix}({trade_query}) ({type_terms}) \"{loc}\" {date_query} {neg_terms}".strip()

            organic = [
                item
                for item in serper_search(serper_key, query, page=page, num=10)
                if not is_blocked_url(item.get("link"))
            ]
            sources = []
            for item in organic:
                text = item.get("snippet", "")
                if fetch_full_pages and item.get("link"):
                    crawled = crawl_domain_contacts(item["link"])
                    extra = []
                    if crawled["emails"]:
                        extra.append("Emails: " + ", ".join(crawled["emails"]))
                    if crawled["phones"]:
                        extra.append("Phones: " + ", ".join(crawled["phones"]))
                    if crawled["text"]:
                        extra.append(crawled["text"])
                    if extra:
                        text = f"{text}\n" + "\n".join(extra)
                if text:
                    sources.append({"title": item.get("title", ""), "link": item.get("link", ""), "text": text})

            for i in range(0, len(sources), batch_size):
                batch = sources[i : i + batch_size]
                extracted = extract_batch_with_retry(
                    client,
                    model_name,
                    batch,
                    record_types,
                    date_hint,
                    f"{csi} - {csi_label}",
                    strict_bidders_only,
                )
                for rec in extracted:
                    d = rec.model_dump()
                    if not clean_str(d.get("csi_division_code")):
                        d["csi_division_code"] = csi
                    d["phone"] = normalize_phone(d.get("phone"))
                    d["phone_source"] = "page/snippet" if d.get("phone") else None
                    d["email_source"] = "page/snippet" if d.get("email") else None
                    if not clean_str(d.get("source_url")) and batch:
                        d["source_url"] = batch[0]["link"]
                    if strict_bidders_only and looks_like_non_bidder(d):
                        continue
                    if zips and (clean_str(d.get("zip_code")) or "") not in zips:
                        continue

                    if auto_gmb_on_scan and not d.get("phone") and gmb_used < max_enrichment_calls:
                        gmb = lookup_gmb_contact(
                            serper_key, d.get("company_name"), d.get("city") or loc, d.get("state")
                        )
                        gmb_used += 1
                        if gmb.get("gmb_phone"):
                            d["phone"] = gmb["gmb_phone"]
                            d["phone_source"] = "gmb"
                        if not clean_str(d.get("website")) and gmb.get("gmb_website"):
                            d["website"] = gmb["gmb_website"]
                        d["gmb_rating"] = gmb.get("gmb_rating")
                        d["gmb_reviews"] = gmb.get("gmb_reviews")
                        d["business_scale"] = gmb.get("business_scale", "Unknown")
                    else:
                        d.setdefault("gmb_rating", None)
                        d.setdefault("gmb_reviews", None)
                        d.setdefault("business_scale", "Unknown")

                    rows.append(d)

            st.session_state.leads_df = merge_records(pd.DataFrame(), rows)
            progress.progress(min(idx / total, 1.0))

        status.success(f"Scan complete. Unique records: {len(st.session_state.leads_df)} | GMB lookups: {gmb_used}")

# --- CRM Sheet & Post-Scan Enrichment Actions ---
if not st.session_state.leads_df.empty:
    f1, f2, f3, f4, f5 = st.columns(5)
    only_missing_phone = f1.checkbox("Missing Phone Only")
    only_missing_email = f2.checkbox("Missing Email Only")
    scale_filter = f3.selectbox("Scale", ["All", "Small", "Normal", "Large", "Unknown"])
    date_filter = f4.text_input("Bid Date Filter", placeholder="e.g. 2026 or Dec")
    kw_filter = f5.text_input("Keyword / CSI / Role", placeholder="owner, estimator, 26")

    view_df = st.session_state.leads_df.copy()
    if strict_bidders_only and "entity_type" in view_df.columns:
        bad_entities = {"agency", "government", "supplier_manufacturer", "aggregator_portal", "job_board"}
        view_df = view_df[~view_df["entity_type"].fillna("").str.lower().isin(bad_entities)]
    if only_missing_phone:
        view_df = view_df[view_df["phone"].apply(is_empty)]
    if only_missing_email:
        view_df = view_df[view_df["email"].apply(is_empty)]
    if scale_filter != "All" and "business_scale" in view_df.columns:
        view_df = view_df[view_df["business_scale"] == scale_filter]
    if date_filter.strip():
        view_df = view_df[view_df["bid_date"].fillna("").str.contains(date_filter.strip(), case=False, na=False)]
    if kw_filter.strip():
        mask = view_df.apply(lambda r: kw_filter.lower() in " ".join(r.astype(str)).lower(), axis=1)
        view_df = view_df[mask]

    edited_df = st.data_editor(view_df, use_container_width=True, num_rows="dynamic")

    st.subheader("⚡ Post-Scan Enrichment Actions (Uses Your Existing Leads)")
    a1, a2, a3, a4 = st.columns(4)

    with a1:
        if st.button("📞 Lookup GMB Missing Phones", use_container_width=True):
            serper_key = st.secrets.get("SERPER_API_KEY", "")
            df_all = st.session_state.leads_df.copy()
            used = 0
            for idx, row in df_all.iterrows():
                if used >= max_enrichment_calls:
                    break
                if is_empty(row.get("phone")):
                    gmb = lookup_gmb_contact(serper_key, row.get("company_name"), row.get("city"), row.get("state"))
                    used += 1
                    if gmb.get("gmb_phone"):
                        df_all.at[idx, "phone"] = gmb["gmb_phone"]
                        df_all.at[idx, "phone_source"] = "gmb"
                    if is_empty(row.get("website")) and gmb.get("gmb_website"):
                        df_all.at[idx, "website"] = gmb["gmb_website"]
                    df_all.at[idx, "gmb_rating"] = gmb.get("gmb_rating")
                    df_all.at[idx, "gmb_reviews"] = gmb.get("gmb_reviews")
                    df_all.at[idx, "business_scale"] = gmb.get("business_scale", "Unknown")
            st.session_state.leads_df = df_all
            st.success(f"GMB enrichment finished ({used} lookups).")
            st.rerun()

    with a2:
        if st.button("✉️ Find Missing Emails (All Leads)", use_container_width=True):
            serper_key = st.secrets.get("SERPER_API_KEY", "")
            df_all = st.session_state.leads_df.copy()
            used = 0
            found = 0
            for idx, row in df_all.iterrows():
                if used >= max_enrichment_calls:
                    break
                if not is_empty(row.get("email")):
                    continue
                company = clean_str(row.get("company_name"))
                if not company:
                    continue
                used += 1
                domain = extract_domain(row.get("website")) or extract_domain(row.get("source_url"))
                emails = []
                if domain and not any(d in domain for d in PLATFORM_DOMAINS.values()) and not is_blocked_url(domain):
                    crawled = crawl_domain_contacts(f"https://{domain}")
                    emails.extend(crawled["emails"])
                if not emails:
                    person = clean_str(row.get("contact_name")) or ""
                    person_clause = f'"{person}" ' if person else ""
                    q = (
                        f'"{company}" {person_clause}("@gmail.com" OR "@{domain}" OR "email" OR "mailto")'
                        if domain
                        else f'"{company}" ("email" OR "@")'
                    )
                    for item in serper_search(serper_key, q, page=1, num=5):
                        blob = f"{item.get('title', '')} {item.get('snippet', '')}"
                        emails.extend([e.lower() for e in EMAIL_REGEX.findall(blob)])
                if emails:
                    df_all.at[idx, "email"] = emails[0]
                    df_all.at[idx, "email_source"] = "domain/serper"
                    found += 1
            st.session_state.leads_df = df_all
            st.success(f"Email finder added {found} emails ({used} leads checked).")
            st.rerun()

    with a3:
        if st.button("👥 Pull Owners, PMs & Plan Holders", use_container_width=True):
            serper_key = st.secrets.get("SERPER_API_KEY", "")
            gemini_key = st.secrets.get("GEMINI_API_KEY", "")
            df_all = st.session_state.leads_df.copy()
            companies = (
                df_all[["company_name", "entity_type", "city", "state", "website", "source_url", "project_name", "csi_division_code"]]
                .dropna(subset=["company_name"])
                .drop_duplicates(subset=["company_name"])
                .head(min(max_enrichment_calls, 25))
            )
            client = genai.Client(api_key=gemini_key)
            added_people = []
            for _, r in companies.iterrows():
                if strict_bidders_only and looks_like_non_bidder(r.to_dict()):
                    continue
                comp = clean_str(r["company_name"])
                if not comp:
                    continue
                dom = extract_domain(r.get("website")) or extract_domain(r.get("source_url"))
                q = f'"{comp}" (owner OR president OR CEO OR estimator OR "project manager" OR "bid manager")'
                results = serper_search(serper_key, q, page=1, num=5)
                sources = [
                    {"title": x.get("title", ""), "link": x.get("link", ""), "text": x.get("snippet", "")}
                    for x in results
                    if not is_blocked_url(x.get("link"))
                ]
                if dom and not any(d in dom for d in PLATFORM_DOMAINS.values()) and not is_blocked_url(dom):
                    crawled = crawl_domain_contacts(f"https://{dom}")
                    if crawled["text"]:
                        sources.append(
                            {"title": f"{comp} team/contact", "link": f"https://{dom}", "text": crawled["text"]}
                        )
                if not sources:
                    continue
                people = extract_people_from_sources(client, model_name, comp, dom, clean_str(r.get("project_name")), sources)
                for p in people:
                    pd_row = p.model_dump()
                    pd_row["company_name"] = clean_str(pd_row.get("company_name")) or comp
                    pd_row["entity_type"] = clean_str(pd_row.get("entity_type")) or "contractor"
                    pd_row["city"] = clean_str(pd_row.get("city")) or clean_str(r.get("city"))
                    pd_row["state"] = clean_str(pd_row.get("state")) or clean_str(r.get("state"))
                    pd_row["csi_division_code"] = clean_str(pd_row.get("csi_division_code")) or clean_str(r.get("csi_division_code"))
                    pd_row["project_name"] = clean_str(pd_row.get("project_name")) or clean_str(r.get("project_name"))
                    pd_row["record_type"] = clean_str(pd_row.get("record_type")) or "decision_maker"
                    pd_row["phone"] = normalize_phone(pd_row.get("phone"))
                    pd_row["phone_source"] = "people_finder" if pd_row.get("phone") else None
                    pd_row["email_source"] = "people_finder" if pd_row.get("email") else None
                    added_people.append(pd_row)
            st.session_state.leads_df = merge_records(st.session_state.leads_df, added_people)
            st.success(f"People finder added {len(added_people)} contact rows.")
            st.rerun()

    with a4:
        st.download_button(
            "📥 Download Filtered CSV",
            data=edited_df.to_csv(index=False).encode("utf-8"),
            file_name="ju_bid_leads_enriched.csv",
            mime="text/csv",
            use_container_width=True,
        )

    if st.button("🧹 Clear CRM"):
        st.session_state.leads_df = pd.DataFrame()
        st.rerun()
else:
    st.info("Set your platforms, CSI divisions, and bid month/year in the sidebar, then click **Run Advanced Bid Scan**.")
