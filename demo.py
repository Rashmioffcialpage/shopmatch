from pathlib import Path
import json

import httpx
import streamlit as st


ROOT = Path(__file__).resolve().parent
API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="ShopMatch",
    page_icon="🛍️",
    layout="wide",
)

st.title("ShopMatch")
st.caption(
    "Discover recommendations powered by collaborative retrieval, "
    "product content, and learning-to-rank."
)

with st.sidebar:
    st.header("Explore")

    mode = st.radio(
        "Recommendation mode",
        ["New user", "Existing user"],
    )

    if mode == "New user":
        user_id = "new-demo-user"
        st.caption(
            "Uses popularity candidates with learned reranking. "
            "No personal history is available."
        )
    else:
        mappings_path = ROOT / "models" / "retrieval_ids.json"
        if not mappings_path.is_file():
            st.error("Local model ID mappings are missing.")
            st.stop()

        mappings = json.loads(
            mappings_path.read_text(encoding="utf-8")
        )
        user_id = st.selectbox(
            "Sample user",
            mappings["user_ids"][:50],
        )
        st.caption(
            "Uses the selected user's frozen training history."
        )

    top_k = st.slider("Number of recommendations", 5, 20, 10)

with st.form("recommend"):
    st.write(
        "Compare recommendations for a new visitor "
        "or an existing dataset user."
    )
    submitted = st.form_submit_button("Find recommendations")

if submitted:
    st.session_state.pop("recommendation_result", None)

    try:
        with st.spinner("Finding recommendations..."):
            response = httpx.post(
                f"{API_URL}/recommendations",
                json={"user_id": user_id, "top_k": top_k},
                timeout=60,
            )
            response.raise_for_status()
            result = response.json()

        st.session_state["recommendation_result"] = result

    except httpx.HTTPStatusError as error:
        st.error(
            f"The API returned HTTP {error.response.status_code}. "
            "Check the API terminal for details."
        )
    except httpx.RequestError:
        st.error(
            "Could not reach ShopMatch. Keep the Docker API "
            "running on port 8000."
        )

result = st.session_state.get("recommendation_result")

if result:
    st.subheader("Your results")
    st.caption(
        f"Results for {result['user_id']} · "
        f"{result['cohort'].replace('_', ' ')}"
    )

    columns = st.columns(3)
    columns[0].metric(
        "Recommendations", len(result["recommendations"])
    )
    columns[1].metric(
        "Candidates considered", result["candidate_count"]
    )
    columns[2].metric(
        "Content profile",
        "Available" if result["has_content_profile"] else "Unavailable",
    )

    for start in range(0, len(result["recommendations"]), 3):
        columns = st.columns(3)

        for column, item in zip(
            columns,
            result["recommendations"][start:start + 3],
        ):
            with column:
                with st.container(border=True):
                    st.caption(f"RECOMMENDATION {item['rank']}")
                    st.subheader(item["title"])
                    st.caption(f"Product ID: {item['item_id']}")
                    st.write(
                        "Candidate sources: "
                        + ", ".join(item["candidate_sources"])
                    )
                    st.caption(
                        f"Ranking score: {item['score']:.3f}"
                    )

    st.caption(
        "Scores are ranking values, not probabilities. "
        "This demo uses historical review data and a fixed catalog."
    )

    st.download_button(
        "Download results",
        data=json.dumps(result, indent=2),
        file_name="shopmatch_recommendations.json",
        mime="application/json",
    )

with st.expander("How ShopMatch works"):
    st.markdown(
        """
1. Retrieve candidates from popularity, learned embeddings,
   and product content.
2. Remove products already reviewed in the user's training history.
3. Rank the candidate pool using LightGBM LambdaRank.

New users receive popularity candidates with learned reranking.
Product titles come from historical metadata; prices and current
availability are not provided.
"""
    )