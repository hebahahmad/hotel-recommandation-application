"""Streamlit front end for the content-based hotel recommender."""
from io import StringIO
from pathlib import Path

import streamlit as st

from recommender import load_hotels, recommend


st.set_page_config(page_title="Hotel Recommendation", page_icon="🏨", layout="wide")
st.title("Find a hotel for your trip")
st.caption("A content-based recommendation system | Data Science portfolio project")

sample_file = Path(__file__).parent / "data" / "sample_hotels.csv"
with st.sidebar:
    st.header("Data source")
    uploaded = st.file_uploader("Upload hotel CSV (optional)", type=["csv"])
    st.caption("Required: Hotel_Name, Hotel_Address, Tags, Average_Score. Country is optional when the address ends with a supported country.")

try:
    if uploaded is None:
        with sample_file.open(encoding="utf-8-sig", newline="") as source:
            hotels = load_hotels(source)
        st.info("Demo mode: hotel names, ratings, and amenities are fictional examples, not real travel listings.")
    else:
        hotels = load_hotels(StringIO(uploaded.getvalue().decode("utf-8-sig")))
        st.success("Using your uploaded dataset. It is not saved by this application.")
except (OSError, ValueError, UnicodeError) as error:
    st.error(f"Unable to load hotel data: {error}")
    st.stop()

countries = sorted({hotel.country for hotel in hotels})
left, right = st.columns(2)
with left:
    country = st.selectbox("Destination country", countries)
    interests = st.multiselect(
        "What matters to you?",
        ["Family", "Business", "Romantic", "Solo", "Spa", "Breakfast", "Parking",
         "Fitness", "City center", "Beach", "Pet friendly", "Accessible", "WiFi"],
    )
with right:
    details = st.text_area("Other preferences", placeholder="Quiet room, museums, airport shuttle...")
    limit = st.slider("Number of recommendations", min_value=1, max_value=10, value=5)

if st.button("Find hotels", type="primary"):
    preferences = " ".join([*interests, details]).strip()
    results = recommend(hotels, country, preferences, limit)
    if not results:
        st.warning("No matching hotels in this country.")
    else:
        st.subheader(f"Recommendations in {country}")
        if preferences and all(result.similarity == 0 for result in results):
            st.warning("No preference words matched the available hotel tags. Results are ordered by rating.")
        for result in results:
            hotel = result.hotel
            with st.container(border=True):
                info, stats = st.columns([3, 1])
                with info:
                    st.markdown(f"**{hotel.name}**")
                    st.write(hotel.address)
                    st.caption(hotel.tags)
                with stats:
                    st.metric("Guest rating", f"{hotel.rating:.1f}/10")
                    st.caption(f"Cosine similarity: {result.similarity:.3f}")
        st.caption("Similarity is a text-matching score from 0 to 1, not a probability or a booking recommendation. Ratings come from the selected dataset.")
