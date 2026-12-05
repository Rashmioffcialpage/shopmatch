from html import escape
from pathlib import Path
import json

import httpx
import streamlit as st


ROOT = Path(__file__).resolve().parent
API_URL = "https://shopmatch-api.onrender.com"

st.set_page_config(
    page_title="ShopMatch · Discover your next favorite",
    page_icon="✦",
    layout="wide",
)

st.markdown(
    """
<style>
.stApp {
    background: #f8f7f4;
    color: #252937;
}

.block-container {
    max-width: 1200px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.nav {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 20px;
    padding: 12px 0 24px;
    border-bottom: 1px solid #e4e0e9;
    margin-bottom: 36px;
}

.brand {
    font-size: 24px;
    font-weight: 700;
    letter-spacing: -1px;
}

.brand span {
    color: #7057c8;
    margin-right: 8px;
}

.nav a {
    color: #686372;
    font-size: 13px;
    text-decoration: none;
}

.eyebrow {
    color: #7057c8;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 2px;
    text-transform: uppercase;
}

.hero h1 {
    color: #292534;
    font-size: clamp(36px, 5vw, 58px);
    font-weight: 650;
    letter-spacing: -2px;
    line-height: 1.12;
    margin: 14px 0 18px;
    padding: 0;
}

.hero h1 span {
    color: #7860c9;
}

.hero p {
    color: #716b7b;
    font-size: 16px;
    line-height: 1.7;
    max-width: 650px;
}

.service-note {
    background: #efecf7;
    color: #6c617f;
    border-radius: 10px;
    font-size: 12px;
    line-height: 1.6;
    padding: 12px 16px;
    margin: 22px 0;
}

[data-testid="stForm"] {
    background: #ffffff;
    border: 1px solid #e4dfec;
    border-radius: 16px;
    padding: 24px;
}

.stFormSubmitButton button {
    background: #7057c8 !important;
    color: #ffffff !important;
    border: 1px solid #7057c8 !important;
    border-radius: 10px;
    min-height: 46px;
}

.stDownloadButton button {
    border-radius: 10px;
}

.results-heading {
    margin: 34px 0 20px;
}

.results-heading h2 {
    color: #292534;
    font-size: 28px;
    letter-spacing: -0.8px;
    margin: 10px 0;
    padding: 0;
}

.results-heading p {
    color: #77717f;
    font-size: 13px;
    overflow-wrap: anywhere;
}

.stats {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 12px;
    margin-bottom: 24px;
}

.stat {
    background: #efecf5;
    border-radius: 12px;
    padding: 18px;
}

.stat strong {
    display: block;
    font-size: 25px;
    font-weight: 600;
    margin-bottom: 4px;
}

.stat span {
    color: #787080;
    font-size: 12px;
}

.product-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 18px;
    margin-bottom: 18px;
}

.product {
    background: #ffffff;
    border: 1px solid #e5dfeb;
    border-radius: 16px;
    overflow: hidden;
    display: flex;
    flex-direction: column;
    transition: transform 0.18s ease, box-shadow 0.18s ease;
}

.product:hover {
    transform: translateY(-3px);
    box-shadow: 0 10px 28px #30294c0d;
}

.product-top {
    background: #eee9f6;
    min-height: 95px;
    padding: 18px;
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
}

.product:nth-child(3n + 2) .product-top {
    background: #eaf0ec;
}

.product:nth-child(3n) .product-top {
    background: #f3ece5;
}

.monogram {
    color: #87759e;
    font-size: 34px;
    font-weight: 500;
    opacity: 0.75;
}

.rank {
    background: #ffffffcc;
    color: #6e617e;
    border-radius: 20px;
    padding: 5px 9px;
    font-size: 10px;
}

.product-body {
    padding: 20px;
    flex: 1;
    display: flex;
    flex-direction: column;
}

.product h3 {
    color: #312b3b;
    font-size: 17px;
    font-weight: 600;
    line-height: 1.5;
    letter-spacing: -0.3px;
    margin: 0 0 12px;
    padding: 0;
    overflow-wrap: anywhere;
}

.product-id {
    color: #938b9b;
    font-size: 11px;
    margin-bottom: 18px;
}

.tags {
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
    margin-top: auto;
}

.tag {
    background: #f2eef8;
    color: #76628f;
    border-radius: 5px;
    padding: 5px 7px;
    font-size: 10px;
}

.product-foot {
    border-top: 1px solid #f0ecf4;
    margin-top: 18px;
    padding-top: 12px;
    display: flex;
    justify-content: space-between;
    color: #8d8397;
    font-size: 11px;
}

.empty-state {
    border: 1px dashed #d8cfe6;
    border-radius: 16px;
    margin: 28px 0;
    padding: 38px 24px;
    text-align: center;
}

.empty-state h3 {
    color: #574369;
    font-size: 21px;
}

.empty-state p {
    color: #82758c;
    font-size: 14px;
    line-height: 1.7;
}

.footer {
    border-top: 1px solid #e4e0e9;
    margin-top: 32px;
    padding-top: 18px;
    color: #918797;
    font-size: 11px;
}

@media (max-width: 850px) {
    .product-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}

@media (max-width: 540px) {
    .product-grid {
        grid-template-columns: 1fr;
    }

    .block-container {
        padding-left: 16px;
        padding-right: 16px;
    }

    .stats {
        gap: 6px;
    }

    .stat {
        padding: 12px 8px;
    }

    .stat strong {
        font-size: 18px;
    }

    .stat span {
        font-size: 10px;
    }
}

@media (prefers-reduced-motion: reduce) {
    .product {
        transition: none;
    }

    .product:hover {
        transform: none;
    }
}
</style>
""",
    unsafe_allow_html=True,
)

st.markdown(
    """
<div class="nav">
    <div class="brand"><span>✦</span>ShopMatch</div>
    <a
        href="https://github.com/Rashmioffcialpage/shopmatch"
        target="_blank"
        rel="noopener noreferrer"
    >Explore the project ↗</a>
</div>

<div class="hero">
    <div class="eyebrow">Discover something that fits</div>
    <h1>Your next favorite,<br>
        <span>thoughtfully matched.</span>
    </h1>
    <p>
        Explore beauty and personal care recommendations.
        Start fresh, or discover picks shaped by an existing
        dataset user's review history.
    </p>
</div>

<div class="service-note">
    The free recommendation service may take several minutes
    to wake up after inactivity.
</div>
""",
    unsafe_allow_html=True,
)

try:
    sample_users = json.loads(
        (ROOT / "sample_users.json").read_text(encoding="utf-8")
    )

    if not isinstance(sample_users, list):
        raise ValueError("Expected a list of sample users")

    sample_users = [
        value
        for value in sample_users
        if isinstance(value, str) and value.strip()
    ]
except (OSError, ValueError):
    sample_users = []

# Outside the form so switching modes immediately updates the controls.
mode = st.radio(
    "Who are we finding picks for?",
    ["New visitor", "Existing dataset user"],
    horizontal=True,
)

with st.form("discovery"):
    st.subheader("Make it your discovery")

    if mode == "Existing dataset user":
        selected_user = st.selectbox(
            "Choose a sample profile",
            sample_users,
            disabled=not sample_users,
        )
        st.caption(
            "Recommendations use this profile's frozen training history."
        )
    else:
        selected_user = None
        st.caption(
            "Start with popular products, ordered by the learned ranker."
        )

    top_k = st.select_slider(
        "Number of recommendations",
        options=[5, 10, 15, 20],
        value=10,
    )

    submitted = st.form_submit_button(
        "Discover my matches →",
        use_container_width=True,
    )

user_id = (
    "new-demo-user"
    if mode == "New visitor"
    else selected_user
)

if submitted:
    st.session_state.pop("recommendation_result", None)

    if not user_id:
        st.error(
            "Sample profiles could not be loaded. "
            "Please try the new visitor option."
        )
    else:
        try:
            with st.spinner(
                "Finding your matches… "
                "The service may need a few minutes to wake up."
            ):
                response = httpx.post(
                    f"{API_URL}/recommendations",
                    json={
                        "user_id": user_id,
                        "top_k": top_k,
                    },
                    timeout=180,
                )
                response.raise_for_status()
                result = response.json()

                required = {
                    "user_id",
                    "cohort",
                    "candidate_count",
                    "recommendations",
                }

                if (
                    not isinstance(result, dict)
                    or not required.issubset(result)
                    or not isinstance(result["recommendations"], list)
                ):
                    raise ValueError("Unexpected API response")

            st.session_state["recommendation_result"] = result

        except httpx.HTTPStatusError:
            st.error(
                "We couldn't prepare your matches right now. "
                "Please try again shortly."
            )
        except httpx.RequestError:
            st.warning(
                "The service may still be waking up. "
                "Wait a few minutes, then select "
                "Discover my matches again."
            )
        except ValueError:
            st.error(
                "The service returned an unexpected response. "
                "Please try again."
            )

result = st.session_state.get("recommendation_result")

if result:
    items = result["recommendations"]
    is_new = result["cohort"] == "cold_user"

    heading = (
        "Popular picks, freshly ranked"
        if is_new
        else "Discoveries for this profile"
    )

    description = (
        "Results for a new visitor"
        if is_new
        else f"Results for {result['user_id']} · historical profile"
    )

    st.markdown(
        f"""
<div class="results-heading">
    <div class="eyebrow">Your discovery edit</div>
    <h2>{escape(heading)}</h2>
    <p>{escape(description)}</p>
</div>
""",
        unsafe_allow_html=True,
    )

    if result["user_id"] != user_id:
        st.info(
            "These results belong to the previously submitted profile. "
            "Select Discover my matches to update them."
        )

    profile_status = (
        "Available"
        if result.get("has_content_profile")
        else "Unavailable"
    )

    st.markdown(
        f"""
<div class="stats">
    <div class="stat">
        <strong>{len(items)}</strong>
        <span>Recommendations</span>
    </div>
    <div class="stat">
        <strong>{int(result["candidate_count"])}</strong>
        <span>Candidates explored</span>
    </div>
    <div class="stat">
        <strong>{profile_status}</strong>
        <span>Content profile</span>
    </div>
</div>
""",
        unsafe_allow_html=True,
    )

    source_labels = {
        "popularity": "Popular pick",
        "embeddings": "Collaborative match",
        "content": "Content match",
    }

    cards = []

    for item in items:
        title = str(item.get("title") or "Untitled product")
        initials = "".join(
            word[0] for word in title.split()[:2]
        ).upper()

        badges = "".join(
            (
                '<span class="tag">'
                + escape(str(source_labels.get(source) or source or "Unknown"))
                + "</span>"
            )
            for source in item.get("candidate_sources", [])
        )

        cards.append(
            f"""
<article class="product">
    <div class="product-top">
        <span class="monogram" aria-hidden="true">
            {escape(initials)}
        </span>
        <span class="rank">
            MATCH {int(item["rank"]):02d}
        </span>
    </div>
    <div class="product-body">
        <h3>{escape(title)}</h3>
        <div class="product-id">
            Product ID · {escape(str(item["item_id"]))}
        </div>
        <div class="tags">{badges}</div>
        <div class="product-foot">
            <span>Ranking score</span>
            <span>{float(item["score"]):.3f}</span>
        </div>
    </div>
</article>
"""
        )

    if cards:
        # Remove indentation/newlines so Markdown treats this as HTML.
        card_html = "".join(
            line.strip()
            for card in cards
            for line in card.splitlines()
        )
        st.markdown(
            '<div class="product-grid">' + card_html + "</div>",
            unsafe_allow_html=True,
        )
    else:
        st.info(
            "No unseen products were found. Try another profile."
        )

    st.caption(
        "Ranking scores are model ordering values, not probabilities. "
        "Letter tiles are decorative; product photos are not provided."
    )

    st.download_button(
        "Download your matches ↓",
        data=json.dumps(result, indent=2),
        file_name="shopmatch_recommendations.json",
        mime="application/json",
    )

else:
    st.markdown(
        """
<div class="empty-state">
    <h3>✦ A new favorite is waiting.</h3>
    <p>
        Choose a visitor type, then discover your matches.<br>
        Try both modes to explore how recommendations change.
    </p>
</div>
""",
        unsafe_allow_html=True,
    )

with st.expander("Behind your matches"):
    st.markdown(
        """
**01 · Discover candidates**

Popularity, collaborative embeddings, and product content
contribute candidates when available.

**02 · Make room for discovery**

Products already reviewed in the selected user's training
history are excluded.

**03 · Rank the matches**

LightGBM LambdaRank orders the candidate pool.
New visitors receive popularity candidates with learned reranking.

This demo uses historical Amazon review metadata and a fixed
training catalog. Prices, current availability, product photos,
and purchase links are not provided.
"""
    )

st.markdown(
    """
<div class="footer">
    ✦ ShopMatch · Historical data. Real model predictions.
</div>
""",
    unsafe_allow_html=True,
)