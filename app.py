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

PLATFORM_DOMAINS = {
    "SAM.gov": "sam.gov",
    "BidNet": "bidnetdirect.com",
    "PlanetBids": "planetbids.com",
    "CIVCAST": "civcastusa.com",
    "AGC / Chapters": "agc.org",
    "ABC Chapters": "abc.org",
    "Procore Network": "network.procore.com",
    "PlanHub": "planhub.com",
    "BidX": "bidx.com",
}

BLOCKED_JOB_DOMAINS = (
    "linkedin.com/jobs",
    "indeed.com",
    "applicantpro.com",
    "ziprecruiter.com",
    "glassdoor.com",
    "monster.com",
)


class BidRecord(BaseModel):
    record_type: str = "plan_holder"
    company_name: str
    contact_name: str | None = None
    contact_title: str | None = None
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


def normalize_phone(phone: str | None) -> str | None:
    if not phone:
        return None
    digits = re.sub(r"\D", "", phone)
    if len(digits) == 11 and digits.startswith("1"):
        digits = digits[1:]
    if len(digits) == 10:
        return f"{digits[:3]}-{digits[3:6]}-{digits[6:]}"
    cleaned = phone.strip()
    return cleaned or None


def classify_scale(reviews: int | None) -> str:
    if reviews is None:
        return "Unknown"
    if reviews <= 20:
        return "Small"
    if reviews <= 100:
        return "Normal"
    return "Large"


def is_job_url(url: str) -> bool:
    low = (url or "").lower()
    return any(bad in low for bad in BLOCKED_JOB_DOMAINS)


def fetch_page_text(url: str, max_chars: int = 3000) -> str:
    if not url or is_job_url(url):
        return ""
    headers = {"User-Agent": "Mozilla/5.0 (compatible; JUBidIntelBot/2.0)"}
    chunks = []
    for target in (url,):
        try:
            r = requests.get(target, headers=headers, timeout=10)
            if r.status_code == 200:
                text = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", r.text, flags=re.S | re.I)
                emails = sorted(set(re.findall(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text)))
                phones = sorted(set(re.findall(r"(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}", text)))
                plain = re.sub(r"<[^>]+>", " ", text)
                plain = re.sub(r"\s+", " ", plain).strip()[:max_chars]
                meta_bits = []
                if emails:
                    meta_bits.append("Emails found: " + ", ".join(emails[:8]))
                if phones:
                    meta_bits.append("Phones found: " + ", ".join(phones[:8]))
                chunks.append((" | ".join(meta_bits) + "\n" if meta_bits else "") + plain)
        except Exception:
            pass

    parsed = urlparse(url)
    if parsed.scheme in ("http", "https") and parsed.netloc:
        base = f"{parsed.scheme}://{parsed.netloc}"
        for path in ("/contact", "/contact-us", "/about"):
            try:
                r = requests.get(base + path, headers=headers, timeout=6)
                if r.status_code == 200:
                    txt = re.sub(r"<[^>]+>", " ", r.text)
                    txt = re.sub(r"\s+", " ", txt).strip()
                    emails = sorted(set(re.findall(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", txt)))
                    phones = sorted(set(re.findall(r"(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}", txt)))
                    if emails or phones:
                        chunks.append(
                            f"Contact page ({path}) -> Emails: {', '.join(emails[:6])} | Phones: {', '.join(phones[:6])}"
                        )
                        break
            except Exception:
                continue

    return "\n".join(chunks)[: max_chars + 1000]


def lookup_gmb_contact(serper_key: str, company: str, city: str | None, state: str | None) -> dict:
    if not serper_key or not company:
        return {}
    loc_str = ", ".join([x for x in (city, state) if x])
    query = f"{company} {loc_str}".strip()
    headers = {"X-API-KEY": serper_key, "Content-Type": "application/json"}

    for endpoint in ("https://google.serper.dev/maps", "https://google.serper.dev/places"):
        try:
            resp = requests.post(
                endpoint,
                headers=headers,
                json={"q": query},
                timeout=15,
            )
            if resp.status_code != 200:
                continue
            data = resp.json()
            items = data.get("places") or data.get("organic") or []
            if not items:
                continue
            top = items[0]
            phone = normalize_phone(top.get("phoneNumber") or top.get("phone"))
            rating = top.get("rating")
            reviews_raw = top.get("ratingCount") or top.get("reviews")
            reviews = int(re.sub(r"\D", "", str(reviews_raw))) if reviews_raw is not None and re.search(r"\d", str(reviews_raw)) else None
            return {
                "gmb_phone": phone,
                "gmb_website": top.get("website"),
                "gmb_address": top.get("address"),
                "gmb_rating": rating,
                "gmb_reviews": reviews,
                "business_scale": classify_scale(reviews),
            }
        except Exception:
            continue
    return {}


def extract_batch_with_retry(
    client: genai.Client,
    model_name: str,
    sources: list[dict],
    record_types: list[str],
    retries: int = 4,
) -> list[BidRecord]:
    payload = "\n\n---\n\n".join(
        f"URL: {s.get('link', '')}\nTitle: {s.get('title', '')}\nContent: {s.get('text', '')}"
        for s in sources
    )
    types_str = ", ".join(record_types) if record_types else "plan_holder, awarded, bid_tab"
    prompt = (
        f"You are an elite construction bid-intelligence extractor for JU Estimating. "
        f"Focus on record types: {types_str}. "
        "Extract EVERY company, subcontractor, plan holder, estimator/project contact, and awarded contractor. "
        "If multiple people or awarded firms appear on one page, emit separate BidRecord entries. "
        "Do NOT treat job postings as bid leads unless a real contractor contact/project is present.\n\n"
        f"{payload}"
    )
    for attempt in range(retries):
        try:
            res = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config={
                    "response_mime_type": "application/json",
                    "response_schema": ExtractionBatch,
                    "temperature": 0.1,
                },
            )
            batch = ExtractionBatch.model_validate_json(res.text)
            return batch.records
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
            return []
        except Exception as e:
            st.warning(f"Batch parse skipped: {str(e)[:160]}")
            return []
    return []


# --- Sidebar: Search Scope & Filters ---
st.sidebar.header("1. Search Mode & Platforms")
search_mode = st.sidebar.radio(
    "Discovery Mode",
    options=["All Public Web", "Specific Platforms", "Custom Domains Only"],
    index=0,
)
selected_platforms = st.sidebar.multiselect(
    "Bid & Directory Platforms",
    options=list(PLATFORM_DOMAINS.keys()),
    default=["SAM.gov", "BidNet", "PlanetBids", "CIVCAST"],
)
custom_domains_raw = st.sidebar.text_input(
    "Custom site: domains (comma-separated)",
    placeholder="dot.ca.gov, houstonbidding.com",
)
record_types = st.sidebar.multiselect(
    "Target Record Types",
    options=["plan_holder", "awarded", "bid_tab", "subcontractor_roster", "rfp_notice"],
    default=["plan_holder", "awarded", "bid_tab"],
)

st.sidebar.header("2. CSI & Territory Filters")
selected_csi = st.sidebar.multiselect(
    "CSI Divisions",
    options=list(CSI_DIVISIONS.keys()),
    format_func=lambda k: f"Div {k} - {CSI_DIVISIONS[k]}",
    default=["26", "27", "09-PAINT"],
)
states_input = st.sidebar.text_input("States", "TX, CA, FL, GA, NY")
cities_input = st.sidebar.text_input("Cities", "Houston, Atlanta, Austin, Dallas")
zips_input = st.sidebar.text_input("ZIP Codes (optional)", "")

st.sidebar.header("3. Scraper & GMB Enrichment")
target_records = st.sidebar.number_input("Target Records (0 = no cap)", min_value=0, max_value=10000, value=200, step=50)
pages_per_query = st.sidebar.slider("Pages per Query", 1, 5, 2)
batch_size = st.sidebar.slider("Sources per Gemini Batch", 2, 10, 5)
fetch_full_pages = st.sidebar.checkbox("Crawl full pages + /contact emails", value=True)
enable_gmb_fallback = st.sidebar.checkbox("GMB / Maps fallback for missing phones", value=True)
max_gmb_lookups = st.sidebar.slider("Max GMB lookups per scan", 0, 200, 40, step=10)
model_name = st.sidebar.selectbox(
    "Gemini Model",
    options=["gemini-2.5-flash-lite", "gemini-3.5-flash-lite", "gemini-3.8-flash"],
    index=0,
)

run_scan = st.sidebar.button("🚀 Run Advanced Bid Scan", type="primary", use_container_width=True)

if "leads_df" not in st.session_state:
    st.session_state.leads_df = pd.DataFrame()

# --- Manual / Portal Export Ingestion ---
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
                chunks.append({"title": uploaded_file.name, "link": "upload://file", "text": raw[i : i + 8000]})
        if gemini_key and chunks:
            client = genai.Client(api_key=gemini_key)
            extracted = extract_batch_with_retry(client, model_name, chunks, record_types)
            new_rows = [r.model_dump() for r in extracted]
            if new_rows:
                df_new = pd.DataFrame(new_rows)
                df_new["phone"] = df_new["phone"].apply(normalize_phone)
                combined = pd.concat([st.session_state.leads_df, df_new], ignore_index=True)
                st.session_state.leads_df = combined.drop_duplicates(subset=["company_name", "email", "project_name"])
                st.success(f"Added {len(new_rows)} records.")

# --- Run Scan ---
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
        trades = [CSI_DIVISIONS.get(c, c) for c in selected_csi] or ["construction"]

        domains = []
        if search_mode == "Specific Platforms":
            domains = [PLATFORM_DOMAINS[p] for p in selected_platforms if p in PLATFORM_DOMAINS]
        elif search_mode == "Custom Domains Only":
            domains = [d.strip().replace("https://", "").replace("http://", "").strip("/") for d in custom_domains_raw.split(",") if d.strip()]

        site_clauses = domains or [None]
        type_terms = " OR ".join(f'"{t.replace("_", " ")}"' for t in record_types) or '"plan holders" OR "awarded"'

        rows = st.session_state.leads_df.to_dict("records") if not st.session_state.leads_df.empty else []
        progress = st.progress(0)
        status = st.empty()

        combos = [
            (loc, trade, dom, page)
            for loc in locations
            for trade in trades
            for dom in site_clauses
            for page in range(1, pages_per_query + 1)
        ]
        total = max(len(combos), 1)
        gmb_used = 0

        for idx, (loc, trade, dom, page) in enumerate(combos, start=1):
            if target_records > 0 and len(rows) >= target_records:
                break
            status.info(f"Scanning {loc} • {trade} • {dom or 'Web'} (p.{page}) — {len(rows)} records")

            site_prefix = f"site:{dom} " if dom else ""
            query = f'{site_prefix}("{trade}") ({type_terms}) "{loc}" -jobs -careers'

            try:
                resp = requests.post(
                    "https://google.serper.dev/search",
                    headers={"X-API-KEY": serper_key, "Content-Type": "application/json"},
                    json={"q": query, "num": 10, "page": page},
                    timeout=25,
                )
            except Exception as e:
                st.warning(f"Search failed: {str(e)[:140]}")
                continue

            if resp.status_code != 200:
                st.warning(f"Serper {resp.status_code}: {resp.text[:140]}")
                continue

            organic = [
                item for item in resp.json().get("organic", [])
                if not is_job_url(item.get("link", ""))
            ]
            sources = []
            for item in organic:
                text = item.get("snippet", "")
                if fetch_full_pages and item.get("link"):
                    full_txt = fetch_page_text(item["link"])
                    if full_txt:
                        text = f"{text}\n{full_txt}"
                if text:
                    sources.append({"title": item.get("title", ""), "link": item.get("link", ""), "text": text})

            for i in range(0, len(sources), batch_size):
                batch = sources[i : i + batch_size]
                extracted = extract_batch_with_retry(client, model_name, batch, record_types)
                for rec in extracted:
                    d = rec.model_dump()
                    d["phone"] = normalize_phone(d.get("phone"))
                    if not d.get("source_url") and batch:
                        d["source_url"] = batch[0]["link"]
                    if zips and (d.get("zip_code") or "").strip() not in zips:
                        continue

                    if enable_gmb_fallback and not d.get("phone") and gmb_used < max_gmb_lookups:
                        gmb = lookup_gmb_contact(serper_key, d.get("company_name", ""), d.get("city") or loc, d.get("state"))
                        gmb_used += 1
                        if gmb.get("gmb_phone"):
                            d["phone"] = gmb["gmb_phone"]
                        if not d.get("website") and gmb.get("gmb_website"):
                            d["website"] = gmb["gmb_website"]
                        d["gmb_rating"] = gmb.get("gmb_rating")
                        d["gmb_reviews"] = gmb.get("gmb_reviews")
                        d["business_scale"] = gmb.get("business_scale", "Unknown")
                    else:
                        d.setdefault("gmb_rating", None)
                        d.setdefault("gmb_reviews", None)
                        d.setdefault("business_scale", "Unknown")

                    rows.append(d)

            df_part = pd.DataFrame(rows).drop_duplicates(
                subset=["company_name", "email", "project_name", "record_type"], keep="first"
            )
            st.session_state.leads_df = df_part
            progress.progress(min(idx / total, 1.0))

        status.success(f"Done. Unique records: {len(st.session_state.leads_df)} | GMB lookups: {gmb_used}")

# --- CRM Workspace & Filters ---
if not st.session_state.leads_df.empty:
    f1, f2, f3, f4 = st.columns(4)
    only_missing_phone = f1.checkbox("Missing Phone Only")
    only_with_email = f2.checkbox("Has Email Only")
    scale_filter = f3.selectbox("Scale Filter", ["All", "Small", "Normal", "Large", "Unknown"])
    type_filter = f4.text_input("Filter Record Type / Keyword", "")

    view_df = st.session_state.leads_df.copy()
    if only_missing_phone and "phone" in view_df.columns:
        view_df = view_df[view_df["phone"].isna() | (view_df["phone"].astype(str).str.strip() == "")]
    if only_with_email and "email" in view_df.columns:
        view_df = view_df[view_df["email"].notna() & (view_df["email"].astype(str).str.strip() != "")]
    if scale_filter != "All" and "business_scale" in view_df.columns:
        view_df = view_df[view_df["business_scale"] == scale_filter]
    if type_filter.strip():
        mask = view_df.apply(lambda r: type_filter.lower() in " ".join(r.astype(str)).lower(), axis=1)
        view_df = view_df[mask]

    edited_df = st.data_editor(view_df, use_container_width=True, num_rows="dynamic")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.download_button(
            "📥 Download Filtered CSV",
            data=edited_df.to_csv(index=False).encode("utf-8"),
            file_name="ju_bid_leads.csv",
            mime="text/csv",
        )
    with c2:
        if enable_gmb_fallback and st.button("📞 Enrich Remaining Missing Phones (GMB)"):
            serper_key = st.secrets.get("SERPER_API_KEY", "")
            df_all = st.session_state.leads_df.copy()
            enriched = 0
            for idx, row in df_all.iterrows():
                if enriched >= max_gmb_lookups:
                    break
                if not str(row.get("phone") or "").strip():
                    gmb = lookup_gmb_contact(serper_key, str(row.get("company_name") or ""), row.get("city"), row.get("state"))
                    enriched += 1
                    if gmb.get("gmb_phone"):
                        df_all.at[idx, "phone"] = gmb["gmb_phone"]
                    if gmb.get("business_scale"):
                        df_all.at[idx, "business_scale"] = gmb["business_scale"]
                    df_all.at[idx, "gmb_rating"] = gmb.get("gmb_rating")
                    df_all.at[idx, "gmb_reviews"] = gmb.get("gmb_reviews")
            st.session_state.leads_df = df_all
            st.rerun()
    with c3:
        if st.button("🧹 Clear CRM"):
            st.session_state.leads_df = pd.DataFrame()
            st.rerun()
else:
    st.info("Configure your platforms, CSI divisions, and GMB fallback in the sidebar, then click **Run Advanced Bid Scan**.")
