import re
import pandas as pd
import requests
import streamlit as st
from google import genai
from pydantic import BaseModel, Field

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
    return f"{digits[:3]}-{digits[3:6]}-{digits[6:]}" if len(digits) == 10 else phone.strip()

# --- Sidebar CRM Filters ---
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

run_scan = st.sidebar.button("🚀 Run Live Bid Scan", type="primary", use_container_width=True)

if "leads_df" not in st.session_state:
    st.session_state.leads_df = pd.DataFrame()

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

        rows = []
        with st.spinner("Scanning public bid records and structuring leads..."):
            for loc in locations[:3]:
                for trade in trades[:2]:
                    q = f'("{trade}" OR "plan holders" OR "bid tabulations") "{loc}" (email OR phone OR bid)'
                    resp = requests.post(
                        "https://google.serper.dev/search",
                        headers={"X-API-KEY": serper_key, "Content-Type": "application/json"},
                        json={"q": q, "num": 8},
                        timeout=25,
                    )
                    if resp.status_code != 200:
                        st.warning(f"Serper returned {resp.status_code}: {resp.text[:150]}")
                        continue

                    for item in resp.json().get("organic", []):
                        snippet = item.get("snippet", "")
                        if not snippet:
                            continue
                        prompt = (
                            f"URL: {item.get('link', '')}\n"
                            f"Title: {item.get('title', '')}\n"
                            f"Content: {snippet}\n\n"
                            "Extract every contractor/bidder with contact info, location, "
                            "2-digit CSI division code, project name, bid date, and bidding status."
                        )
                        res = client.models.generate_content(
                            model="gemini-2.5-flash",
                            contents=prompt,
                            config={
                                "response_mime_type": "application/json",
                                "response_schema": ExtractionBatch,
                                "temperature": 0.1,
                            },
                        )
                        batch = ExtractionBatch.model_validate_json(res.text)
                        for lead in batch.leads:
                            lead.phone = normalize_phone(lead.phone)
                            lead.source_url = item.get("link", "")
                            if zips and (lead.zip_code or "").strip() not in zips:
                                continue
                            rows.append(lead.model_dump())

        if rows:
            df = pd.DataFrame(rows).drop_duplicates(subset=["company_name", "email"])
            st.session_state.leads_df = df
            st.success(f"Found {len(df)} structured leads!")
        else:
            st.info("No matching leads returned for this scan. Try broader city/division filters.")

# --- Live CRM Table ---
if not st.session_state.leads_df.empty:
    edited_df = st.data_editor(
        st.session_state.leads_df,
        use_container_width=True,
        num_rows="dynamic",
    )
    csv_bytes = edited_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "📥 Download Leads CSV",
        data=csv_bytes,
        file_name="bid_leads.csv",
        mime="text/csv",
    )
else:
    st.info("Set your filters in the left sidebar and click **Run Live Bid Scan** to populate your CRM.")
