import streamlit as st
from home import agent

# ----------------------------------------
# Page Configuration
# ----------------------------------------

st.set_page_config(
    page_title="🌍 VoyageAI",
    page_icon="✈️",
    layout="wide"
)

# ----------------------------------------
# CSS
# ----------------------------------------

st.markdown("""
<style>

.main {
    background:#0f172a;
}

.header{
    text-align:center;
    color:white;
    font-size:42px;
    font-weight:bold;
}

.sub{
    text-align:center;
    color:#cbd5e1;
    font-size:18px;
    margin-bottom:30px;
}

.block{
    background:#1e293b;
    border-radius:15px;
    padding:20px;
    margin-bottom:15px;
}

.footer{
    text-align:center;
    color:gray;
    margin-top:40px;
}

</style>
""", unsafe_allow_html=True)

# ----------------------------------------
# Cache Agent
# ----------------------------------------

@st.cache_resource
def load_agent():
    return agent

travel_agent = load_agent()

# ----------------------------------------
# Session State
# ----------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

# ----------------------------------------
# Sidebar
# ----------------------------------------

with st.sidebar:

    st.title("🌍 VoyageAI")

    st.markdown("---")

    st.write("### Features")

    st.success("🌦 Live Weather")

    st.success("🏨 Hotel Search")

    st.success("🍽 Restaurant Search")

    st.success("📍 Tourist Attractions")

    st.success("📰 Travel News")

    st.success("🤖 AI Itinerary")

    st.markdown("---")

    st.info(
        """
Example Queries

• Plan a 4 day Jaipur trip

• Best restaurants in Delhi

• Weather in Goa

• Hotels in Manali
"""
    )

    st.markdown("---")

    if st.button("🗑 Clear Chat"):

        st.session_state.messages=[]

        st.rerun()

# ----------------------------------------
# Header
# ----------------------------------------

st.markdown(
    "<div class='header'>🌍 VoyageAI</div>",
    unsafe_allow_html=True
)

st.markdown(
    "<div class='sub'>Your Intelligent AI Travel Planner</div>",
    unsafe_allow_html=True
)

# ----------------------------------------
# Chat History
# ----------------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

# ----------------------------------------
# Chat Input
# ----------------------------------------

user_prompt = st.chat_input(
    "Where would you like to travel?"
)

if user_prompt:

    st.session_state.messages.append(
        {
            "role":"user",
            "content":user_prompt
        }
    )

    with st.chat_message("user"):

        st.markdown(user_prompt)

    with st.chat_message("assistant"):

        placeholder = st.empty()

        with st.spinner("✈️ Planning your journey..."):

            try:

                result = travel_agent.invoke(
                    {
                        "messages":[
                            {
                                "role":"user",
                                "content":user_prompt
                            }
                        ]
                    }
                )

                answer = result["messages"][-1].content

            except Exception as e:

                answer = f"❌ {e}"

        placeholder.markdown(answer)

    st.session_state.messages.append(
        {
            "role":"assistant",
            "content":answer
        }
    )

# ----------------------------------------
# Footer
# ----------------------------------------

st.markdown("---")

st.markdown(
    "<div class='footer'>Made with ❤️ using LangChain • OpenRouter • OpenWeather • Tavily • Foursquare</div>",
    unsafe_allow_html=True
)