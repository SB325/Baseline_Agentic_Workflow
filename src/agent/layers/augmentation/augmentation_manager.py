import pdb
import sys
from pathlib import Path
parent_dir = str(Path(__file__).resolve().parent)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)
from bravesearch_mcp_client import BraveMCPClient
from schemas.bravesearch_schemas import TOOL_SCHEMAS
from firecrawl_mcp_client import Firecrawl_MCP_Client
import anyio
import asyncio
import json
import os
from ruamel.yaml import YAML
import urllib
from pydantic import ValidationError

class AugmentationManager():
    def __init__(self, *, tool_config):
        self.brave_client = BraveMCPClient(tool_config=tool_config.get('brave_config', None))
        self.firecrawl_client = Firecrawl_MCP_Client(tool_config=tool_config.get('firecrawl_config', None))
        print(f"Server alive before initialization? {self.brave_client.is_running}")
        self.toolbox = None

    async def tool_connect(self):
        await self.brave_client.connect()
        print(f"Server alive after initialization? {self.brave_client.is_running}") # True
        self.toolbox = await self.brave_client.get_vllm_tools_schema()
        print(f"Successfully converted {len(self.toolbox)} tools for llm.chat().")
            
    async def tool_disconnect(self):
        await self.brave_client.disconnect()
        print(f"Server status post-teardown: {self.brave_client.is_running}") # False

    def show_tools(self):
        return self.toolbox

    async def call_tools_for_llm_response(self, message: list):
        # takes llm response, checks it for a tool call, and if present, runs the tool and presents the MCP response
        # response_data = json.loads(llm_response.read())

        # choice = response_data["choices"][0]
        # message = choice["message"]
        
        try:
            full_results = {
                'brave_results': [],
                'firecrawl_results': [],
            }
            for tool_call in message:
                func_data = tool_call["function"]
                function_name = func_data["name"]
                raw_arguments = func_data["arguments"]

                if self.brave_client.tool_config.get(function_name,{}).get('count',None):
                    raw_arguments['count'] = self.brave_client.tool_config[function_name]['count']

                print(f"[VLLM ATTEMPT] Model generated tool call: '{function_name}'")
                print(f"[VLLM PAYLOAD] Raw JSON String: {raw_arguments}")
                
                # Validate tool request object
                schema_cls = TOOL_SCHEMAS.get(function_name)
                
                if not schema_cls:
                    print(f"[VALIDATION FAILED] Unknown tool name encountered: {function_name}")
                    continue

                try:
                    # Parse raw string JSON safely
                    # parsed_json = json.loads(raw_arguments)
                    parsed_json = raw_arguments
                    # Enforce argument json validation using Pydantic
                    validated_arguments = schema_cls(**parsed_json)
                    print("[VALIDATION PASSED] Tool call syntax and arguments conform fully to the JSON Schema!")
        
                    brave_result = await self.query(target_tool=function_name, search_args=parsed_json)
                    
                    records = [
                        json.loads(line)
                        for line in brave_result.splitlines()
                        if line.strip()
                    ]
                    
                    # for each url in brave_results, scrape contents concurrently
                    async def scrape_one(result):
                        return await self.firecrawl_client.query(
                            target_tool="firecrawl_scrape",
                            search_args={
                                "url": result['url'],
                                "formats": ['summary'],
                                "onlyMainContent": True,
                                "excludeTags": ["nav", "footer", "aside", "script", "style", "form", "iframe"],
                                "includeTags": ["article", "main"],
                                "headers": {
                                    "Custom-Header-For-Target-Site": "value"
                                }
                            }
                        )

                    firecrawl_scrapes = await asyncio.gather(
                        *[scrape_one(result) for result in records],
                        return_exceptions=True
                    )

                    for result, scrape_result in zip(records, firecrawl_scrapes):
                        full_results['brave_results'].append(result)
                        full_results['firecrawl_results'].append(scrape_result)

                except json.JSONDecodeError as e:
                    print(f"[VALIDATION FAILED] Invalid JSON structure returned by vLLM.\n{e}")
                except ValidationError as e:
                    print(f"[VALIDATION FAILED] Parameter data type mismatches or missing required keys:\n{e}")
        
        except urllib.error.URLError as e:
            print(f"Connection to local vLLM instance failed: {e.reason}")

        return full_results

    async def query(self, target_tool: str, search_args: dict):
        raw_web_context = await self.brave_client.execute_search(target_tool, search_args)
        print("--- Gathered Search Payload for vLLM Context ---")
        # print(raw_web_context[:300] + "...") # Preview output snippet

        # Parse url fields and get clean markdown of content from firecrawl API

        return raw_web_context

    async def __aenter__(self):
        """Triggers automatically when entering the 'async with' block."""
        await self.tool_connect()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Triggers automatically when exiting the 'async with' block, even on errors."""
        await self.tool_disconnect()

async def main(config: dict):
    # aenter and aexit run tool_connect and disconnect automatically
    # ****** TOOL FUNCTIONS ($0.005 per request) ********
    # brave_web_search - 
    # brave_local_search - Searches for local businesses, restaurants, and physical places
    # brave_news_search - Pulls current news articles and breaking updates
    # brave_image_search - Finds images across the web, returning metadata like image URLs, 
    #           dimensions, and properties
    # brave_video_search - Searches for videos and returns rich metadata including titles, 
    #           descriptions, durations, and thumbnail URLs
    # brave_place_search - : Used in tandem with local search to gather deeper, targeted 
    #           details on specific geographic points of interest
    # brave_llm_context / brave_summarizer - Fetches heavily optimized web page content or 
    #           AI-generated summaries specifically formatted to reduce token usage and 
    #           ground LLM responses
    #
    # Configure available subset of tools and parameters for the LLM to select from using a
    #   .json file in the home directory. The augmentation layer will look for this file
    #   and use it to downselect from the complete set. LLM prompt requests for tools will
    #   be validated against this pydantic subset in case it discovers unselected tools/
    #   parameters from an online search.
    # ******************************************

    async with AugmentationManager(config=config) as manager:
        search_results = []
        tools = list(config['brave_config'].keys())
        # Currently only using single brave tool
        for tool in tools:
            search_results.append(
                    await manager.query(
                    target_tool=tool, 
                    search_args={"query": "vLLM performance optimization 2026",
                        "count": 2}
                )
            )

        found_tools = manager.show_tools()
        print(f"Using {len(found_tools)} tools.")
    
    return search_results if search_results else f"No Search results with \n{found_tools}\ntools."

if __name__ == "__main__":
    brave_config_file = "brave_config.yaml"
    firecrawl_config_file = "firecrawl_config.yaml"
    current_dir = Path(__file__).resolve().parent
    brave_path = os.path.join(current_dir, brave_config_file)
    firecrawl_path = os.path.join(current_dir, firecrawl_config_file)
    
    if Path(brave_path).exists():
        print("Found brave config.")
        yaml = YAML(typ='safe') # Targets YAML 1.2 strictly
        with open(brave_path, "r") as f:
            brave_config = yaml.load(f).get('functions', None)

    if Path(firecrawl_path).exists():
        print("Found Firecrawl config.")
        yaml = YAML(typ='safe') # Targets YAML 1.2 strictly
        with open(firecrawl_path, "r") as f:
            firecrawl_config = yaml.load(f).get('functions', None)

    if not (brave_config or firecrawl_config):
        print(f"Missing configs for tool functions to include!\n\n" + \
            "Without a config yaml, the FULL suite of function " + \
            "calls will be provided to the LLM, *severely* limiting " + \
            "the context window!\n\n")

    results = anyio.run(main, {'brave_config': brave_config, 
            'firecrawl_config': firecrawl_config
            })
    
    print(results)