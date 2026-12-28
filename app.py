import re
import time
import pandas as pd
import requests
import streamlit as st
from google import genai
from google.genai import errors as genai_errors
from pydantic import BaseModel

st.set_page_config(page_title="Bid Intel CRM", layout="wide")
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


class ContractorLead(BaseModel):
    company_name: str
    contact_name: str | None = None
    phone: str | None = None
    email: str | None = None
    city: str | None = None
    state: str | None = None
    zip_code: str | None = None
    csi_division_code: str | None = None
    project_name: str | None = None
    bid_date: str | None = None
    bidding_status: str = "unknown"
    source_url: str = ""


class ExtractionBatch(BaseModel):
    leads: list[ContractorLead]


def normalize_phone(phone: str | None) -> str | None:
    if not phone:
        return None
    digits = re.sub(r"\D", "", phone)
    if len(digits) == 11 and digits.startswith("1"):
        digits = digits[1:]
    return (
        f"{digits[:3]}-{digits[3:6]}-{digits[6:]}"
        if len(digits) == 10
        else phone.strip()
    )


def fetch_page_text(url: str, max_chars: int = 2500) -> str:
    try:
        r = requests.get(
            url,
            headers={"User-Agent": "Mozilla/5.0 (compatible; BidIntelBot/1.0)"},
            timeout=10,
        )
        if r.status_code != 200:
            return ""
        text = re.sub(r"<[^>]+>", " ", r.text)
        text = re.sub(r"\s+", " ", text).strip()
        return text[:max_chars]
    except Exception:
        return ""


def extract_batch_with_retry(
    client: genai.Client,
    model_name: str,
    sources: list[dict],
    retries: int = 3,
) -> list[ContractorLead]:
    payload = "\n\n---\n\n".join(
        f"URL: {s.get('link', '')}\nTitle: {s.get('title', '')}\nContent: {s.get('text', '')}"
        for s in sources
    )
    prompt = (
        "Extract every contractor, subcontractor, or bidder mentioned below with contact info, "
        "city, state, zip_code, 2-digit csi_division_code, project_name, bid_date, and bidding_status.\n\n"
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
            return batch.leads
        except genai_errors.ClientError as e:
            msg = str(e)
            if "429" in msg and attempt < retries - 1:
                time.sleep(2 ** (attempt + 1))
                continue
            st.warning(f"Gemini skipped a batch ({msg[:180]})")
            return []
        except Exception as e:
            st.warning(f"Batch parse skipped: {str(e)[:160]}")
            return []
    return []


# --- Sidebar CRM Filters & Scraper Controls ---
st.sidebar.header("Lead Filters")
selected_csi = st.sidebar.multiselect(
    "CSI Divisions",
    options=list(CSI_DIVISIONS.keys()),
    format_func=lambda k: f"Div {k} - {CSI_DIVISIONS[k]}",
    default=["26", "27", "09"],
)
states_input = st.sidebar.text_input("States (comma-separated)", "TX, CA, FL, GA, NY")
cities_input = st.sidebar.text_input("Cities (comma-separated)", "Houston, Atlanta")
zips_input = st.sidebar.text_input("ZIP Codes (optional, comma-separated)", "")

st.sidebar.header("Scale & Extraction")
target_leads = st.sidebar.number_input(
    "Target Leads (0 = no cap)",
    min_value=0,
    max_value=5000,
    value=100,
    step=25,
)
pages_per_query = st.sidebar.slider("Pages per Query", min_value=1, max_value=5, value=2)
batch_size = st.sidebar.slider("Snippets per Gemini Batch", min_value=2, max_value=10, value=6)
fetch_full_pages = st.sidebar.checkbox("Fetch full page text (slower, richer)", value=False)
model_name = st.sidebar.selectbox(
    "Gemini Model",
    options=[
        "gemini-3.5-flash-lite",
        "gemini-3.8-flash",
        "gemini-helium",
    ],
    index=0,
)

run_scan = st.sidebar.button("🚀 Run Live Bid Scan", type="primary", use_container_width=True)

if "leads_df" not in st.session_state:
    st.session_state.leads_df = pd.DataFrame()

# Optional direct paste/upload expander so you can extract leads without Serper credits
with st.expander("📋 Direct Paste / Upload Bid Text (Unlimited, No Serper Credits)"):
    pasted_bids = st.text_area("Paste plan holders, bid tabs, or emails", height=120)
    uploaded_txt = st.file_uploader("Or upload .txt / .csv raw records", type=["txt", "csv"])
    if st.button("Extract Pasted / Uploaded Records"):
        gemini_key = st.secrets.get("GEMINI_API_KEY", "")
        raw_chunks = []
        if pasted_bids.strip():
            raw_chunks.append(
                {"title": "Pasted Bids", "link": "manual://paste", "text": pasted_bids[:12000]}
            )
        if uploaded_txt is not None:
            content = uploaded_txt.read().decode("utf-8", errors="ignore")
            for i in range(0, len(content), 8000):
                raw_chunks.append(
                    {
                        "title": uploaded_txt.name,
                        "link": "upload://file",
                        "text": content[i : i + 8000],
                    }
                )
        if gemini_key and raw_chunks:
            client = genai.Client(api_key=gemini_key)
            leads = extract_batch_with_retry(client, model_name, raw_chunks)
            new_rows = [l.model_dump() for l in leads]
            if new_rows:
                combined = pd.concat(
                    [st.session_state.leads_df, pd.DataFrame(new_rows)],
                    ignore_index=True,
                )
                st.session_state.leads_df = combined.drop_duplicates(
                    subset=["company_name", "email"]
                )
                st.success(f"Added {len(new_rows)} leads from manual input.")

if run_scan:
    serper_key = st.secrets.get("SERPER_API_KEY", "")
    gemini_key = st.secrets.get("GEMINI_API_KEY", "")

    if not serper_key or not gemini_key:
        st.error("Missing API keys in Streamlit Secrets (SERPER_API_KEY / GEMINI_API_KEY).")
    else:
        client = genai.Client(api_key=gemini_key)
        cities = [c.strip() for c in cities_input.split(",") if c.strip()]
        states = [s.strip().upper() for s in states_input.split(",") if s.strip()]
        zips = [z.strip() for z in zips_input.split(",") if z.strip()]
        locations = cities or states or ["US"]
        trades = [CSI_DIVISIONS.get(c, c) for c in selected_csi] or ["construction"]

        rows = (
            st.session_state.leads_df.to_dict("records")
            if not st.session_state.leads_df.empty
            else []
        )
        progress = st.progress(0)
        status = st.empty()

        combos = [
            (loc, trade, page)
            for loc in locations
            for trade in trades
            for page in range(1, pages_per_query + 1)
        ]
        total_steps = max(len(combos), 1)

        for idx, (loc, trade, page) in enumerate(combos, start=1):
            if target_leads > 0 and len(rows) >= target_leads:
                break
            status.info(f"Scanning {loc} • {trade} (page {page}) — {len(rows)} leads collected")
            q = f'("{trade}" OR "plan holders" OR "bid tabulations") "{loc}" (email OR phone OR bid)'
            try:
                resp = requests.post(
                    "https://google.serper.dev/search",
                    headers={"X-API-KEY": serper_key, "Content-Type": "application/json"},
                    json={"q": q, "num": 10, "page": page},
                    timeout=25,
                )
            except Exception as e:
                st.warning(f"Search request failed: {str(e)[:140]}")
                continue

            if resp.status_code != 200:
                st.warning(f"Serper {resp.status_code}: {resp.text[:140]}")
                continue

            organic = resp.json().get("organic", [])
            sources = []
            for item in organic:
                text = item.get("snippet", "")
                if fetch_full_pages and item.get("link"):
                    full_txt = fetch_page_text(item["link"])
                    if full_txt:
                        text = full_txt
                if text:
                    sources.append(
                        {
                            "title": item.get("title", ""),
                            "link": item.get("link", ""),
                            "text": text,
                        }
                    )

            for i in range(0, len(sources), batch_size):
                batch_sources = sources[i : i + batch_size]
                leads = extract_batch_with_retry(client, model_name, batch_sources)
                for lead in leads:
                    lead.phone = normalize_phone(lead.phone)
                    if not lead.source_url and batch_sources:
                        lead.source_url = batch_sources[0]["link"]
                    if zips and (lead.zip_code or "").strip() not in zips:
                        continue
                    rows.append(lead.model_dump())

            df_partial = pd.DataFrame(rows).drop_duplicates(
                subset=["company_name", "email"], keep="first"
            )
            st.session_state.leads_df = df_partial
            progress.progress(min(idx / total_steps, 1.0))

        status.success(
            f"Scan complete. Total unique leads in CRM: {len(st.session_state.leads_df)}"
        )

# --- Live CRM Table ---
if not st.session_state.leads_df.empty:
    edited_df = st.data_editor(
        st.session_state.leads_df,
        use_container_width=True,
        num_rows="dynamic",
    )
    st.session_state.leads_df = edited_df
    c1, c2 = st.columns([1, 1])
    with c1:
        st.download_button(
            "📥 Download Leads CSV",
            data=edited_df.to_csv(index=False).encode("utf-8"),
            file_name="bid_leads.csv",
            mime="text/csv",
        )
    with c2:
        if st.button("🧹 Clear Table"):
            st.session_state.leads_df = pd.DataFrame()
            st.rerun()
else:
    st.info(
        "Set your filters in the left sidebar and click **Run Live Bid Scan** to populate your CRM."
    )
