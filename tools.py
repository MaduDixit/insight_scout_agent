from langchain_community.tools import DuckDuckGoSearchRun

def search_web(query):
    """
    Searches the web for the given query using DuckDuckGo.
    """
    search_tool = DuckDuckGoSearchRun()
    result = search_tool.invoke(query)
    return result

# Simple test block
if __name__ == "__main__":
    print("Testing search tool...")
    print(search_web("Who won the Super Bowl 2024?"))