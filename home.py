from langchain_openrouter import ChatOpenRouter
from dotenv import load_dotenv
load_dotenv()

model = ChatOpenRouter(
    model_name="openai/gpt-4.1-mini",
    temperature=0.7,
    max_tokens=1000
)

import os
import requests
from functools import lru_cache
from langchain.tools import tool

# Reused connection + timeout = faster requests, no silent hangs
http = requests.Session()
TIMEOUT = 6

# ---------------- Weather Tool ----------------

weather_api_key = os.getenv("OPENWEATHER_API_KEY")


@lru_cache(maxsize=64)
def _fetch_weather(city: str):
    url = "https://api.openweathermap.org/data/2.5/weather"
    params = {
        "q": city,
        "appid": weather_api_key,
        "units": "metric"
    }

    try:
        response = http.get(url, params=params, timeout=TIMEOUT)
    except requests.exceptions.RequestException as e:
        return f"Weather API timed out or unreachable: {e}"

    data = response.json()

    if response.status_code != 200:
        print(f"[weather_tool] {response.status_code}: {data}")
        return f"Unable to fetch weather (reason: {data.get('message', 'unknown error')})"

    weather = {
        "City": data["name"],
        "Temperature": f"{data['main']['temp']} °C",
        "Feels Like": f"{data['main']['feels_like']} °C",
        "Humidity": f"{data['main']['humidity']}%",
        "Weather": data["weather"][0]["description"],
        "Wind Speed": f"{data['wind']['speed']} m/s"
    }

    return weather


@tool
def weather_tool(city: str) -> str:
    """
    Get current weather information for a city.
    """
    return _fetch_weather(city.strip().lower())


# ---------------- Places Tool (Foursquare) ----------------

FOURSQUARE_API_KEY = os.getenv("FOURSQUARE_API_KEY")


@lru_cache(maxsize=128)
def _fetch_places(city: str, category: str):
    url = "https://places-api.foursquare.com/places/search"

    headers = {
        "Authorization": f"Bearer {FOURSQUARE_API_KEY}",
        "X-Places-Api-Version": "2025-06-17",
        "Accept": "application/json"
    }

    params = {
        "near": city,
        "query": category,
        "limit": 5
    }

    try:
        response = http.get(url, headers=headers, params=params, timeout=TIMEOUT)
    except requests.exceptions.RequestException as e:
        return f"Places API timed out or unreachable: {e}"

    if response.status_code != 200:
        print(f"[search_places] {response.status_code}: {response.text}")
        return f"Unable to fetch places (status {response.status_code}). Do not substitute guessed data — tell the user this failed."

    data = response.json()
    places = []

    for place in data.get("results", []):
        name = place.get("name")
        address = place.get("location", {}).get(
            "formatted_address",
            "Address unavailable"
        )
        places.append(f"{name}\nAddress: {address}")

    if not places:
        return "No places found."

    return "\n\n".join(places)


@tool
def search_places(city: str, category: str) -> str:
    """
    Search places in a city.

    Categories:
    - hotel
    - restaurant
    - tourist attraction
    - museum
    - park
    - shopping mall
    """
    return _fetch_places(city.strip().lower(), category.strip().lower())


# ---------------- Web Search Tool (Tavily) ----------------

from tavily import TavilyClient

tavily_api_key = os.getenv("TAVILY_API_KEY")
client = TavilyClient(api_key=tavily_api_key)


@lru_cache(maxsize=64)
def _fetch_web_search(query: str):
    try:
        response = client.search(query=query, max_results=3)
        results = response.get("results", [])

        if not results:
            return "No information found."

        output = []
        for i, result in enumerate(results, 1):
            output.append(
                f"{i}. {result.get('title')}\n"
                f"{result.get('content')}\n"
                f"Source: {result.get('url')}\n"
            )

        return "\n\n".join(output)

    except Exception as e:
        print(f"[web_search] error: {e}")
        return f"Web search failed: {e}"


@tool
def web_search(query: str) -> str:
    """
    Search the internet for up-to-date information.

    Use this tool whenever the user asks about:
    - latest news
    - travel advisories
    - current events
    - festivals
    - road closures
    - weather alerts
    - visa updates
    - anything requiring recent information
    """
    return _fetch_web_search(query.strip().lower())


# ---------------- Agent ----------------

from langchain.agents import create_agent

agent = create_agent(
    model=model,
    tools=[
        weather_tool,
        search_places,
        web_search
    ],
    system_prompt="""
You are VoyageAI.

You are an intelligent travel planner.

When required,
use the available tools.

Call each tool at most once per city/category per turn — do not repeat
identical tool calls.

Always generate detailed travel plans.
"""
)
from langchain_core.messages import HumanMessage

# print("__" * 50)
# print("Welcome to VoyageAI")

# conversation = []

# while True:
#     prompt = input("You: ")

#     if prompt.lower() in ["exit", "quit"]:
#         break

#     conversation.append(HumanMessage(content=prompt))

#     result = agent.invoke({
#         "messages": conversation
#     })

#     ai_message = result["messages"][-1]

#     print("VoyageAI:", ai_message.content)

#     conversation.append(ai_message)
if __name__ == "__main__":

    from langchain_core.messages import HumanMessage

    print("__" * 50)
    print("Welcome to VoyageAI")

    conversation = []

    while True:

        prompt = input("You: ")

        if prompt.lower() in ["exit", "quit"]:
            break

        conversation.append(HumanMessage(content=prompt))

        result = agent.invoke(
            {
                "messages": conversation
            }
        )

        ai_message = result["messages"][-1]

        print("VoyageAI:", ai_message.content)

        conversation.append(ai_message)