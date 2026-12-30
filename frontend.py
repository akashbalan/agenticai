import streamlit as st
import requests

st.set_page_config(page_title="DealPrep AI", page_icon="🤝")

st.title("🤝 DealPrep AI")
st.write("Your AI-powered sales meeting preparation assistant")

company = st.text_input("Target Company", placeholder="e.g. JPMorgan Chase")

product = st.text_area(
    "Your Product / Service",
    placeholder="Describe the product you want to offer"
)

purpose = st.selectbox(
    "Meeting Purpose",
    ["Product Demonstration", "Sales Discussion", "Partnership Discussion"]
)

attendee = st.text_input(
    "Meeting With",
    placeholder="e.g. Chief Information Security Officer"
)

if st.button("Generate Meeting Brief"):

    if not company or not product or not attendee:
        st.warning("Please fill in all the fields.")

    else:
        payload = {
            "company": company,
            "product": product,
            "purpose": purpose,
            "attendee": attendee
        }

        with st.spinner("AI agents are preparing your meeting brief..."):

            try:
                response = requests.post(
                    "http://127.0.0.1:5000/generate",
                    json=payload,
                    timeout=300
                )

                if response.status_code == 200:
                    result = response.json()["result"]

                    st.success("Meeting brief generated!")
                    st.markdown(result)

                else:
                    st.error(f"Backend error: {response.text}")

            except requests.exceptions.RequestException as e:
                st.error(f"Could not connect to Flask backend: {e}")