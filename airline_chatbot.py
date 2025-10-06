"""
Airline Customer Service Chatbot
This chatbot uses LangChain and NVIDIA AI Endpoints to create an airline support bot
that helps clients find out about their flight using a running state chain approach.
"""

# ============================================================================
# IMPORTS AND DEPENDENCIES
# ============================================================================

import os
import warnings
from functools import partial
from typing import Dict, Union, Optional, List
from operator import itemgetter

# Load environment variables from .env file
from dotenv import load_dotenv
load_dotenv()

# Suppress Gradio deprecation warnings about tuple format
warnings.filterwarnings('ignore', category=UserWarning, module='gradio')

# LangChain imports
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain.schema.runnable import (
    RunnableBranch,
    RunnableMap,

    RunnablePassthrough,
)
from langchain.schema.runnable.passthrough import RunnableAssign
from langchain.output_parsers import PydanticOutputParser

# Pydantic for data validation
from pydantic import BaseModel, Field

# Gradio for UI
import gradio as gr

# Rich for pretty printing (optional)
from rich.console import Console
from rich.style import Style

# ============================================================================
# ENVIRONMENT SETUP
# ============================================================================

# Load your NVIDIA API key from environment variable
# To set it up, create a .env file or export it in your shell:
# export NVIDIA_API_KEY="your-api-key-here"
# Or create a .env file with: NVIDIA_API_KEY=your-api-key-here

nvidia_api_key = os.getenv("NVIDIA_API_KEY")
if not nvidia_api_key:
    raise ValueError(
        "NVIDIA_API_KEY not found in environment variables.\n"
        "Please set it by:\n"
        "  1. Creating a .env file with: NVIDIA_API_KEY=your-api-key-here\n"
        "  2. Or export it in terminal: export NVIDIA_API_KEY='your-api-key-here'\n"
        "  3. Or set it in your shell profile (~/.zshrc or ~/.bashrc)"
    )

os.environ["NVIDIA_API_KEY"] = nvidia_api_key

# Setup pretty printing
console = Console()
base_style = Style(color="#76B900", bold=True)
pprint = partial(console.print, style=base_style)

# ============================================================================
# DATABASE RETRIEVAL FUNCTION
# ============================================================================

def get_flight_info(d: dict) -> str:
    """
    Example of a retrieval function which takes a dictionary as key. Resembles SQL DB Query
    """
    req_keys = ['first_name', 'last_name', 'confirmation']
    assert all((key in d) for key in req_keys), f"Expected dictionary with keys {req_keys}, got {d}"

    ## Static dataset. get_key and get_val can be used to work with it, and db is your variable
    keys = req_keys + ["departure", "destination", "departure_time", "arrival_time", "flight_day"]
    values = [
        ["Jane", "Doe", 12345, "San Jose", "New Orleans", "12:30 PM", "9:30 PM", "tomorrow"],
        ["John", "Smith", 54321, "New York", "Los Angeles", "8:00 AM", "11:00 AM", "Sunday"],
        ["Alice", "Johnson", 98765, "Chicago", "Miami", "7:00 PM", "11:00 PM", "next week"],
        ["Bob", "Brown", 56789, "Dallas", "Seattle", "1:00 PM", "4:00 PM", "yesterday"],
    ]
    get_key = lambda d: "|".join([d['first_name'], d['last_name'], str(d['confirmation'])])
    get_val = lambda l: {k:v for k,v in zip(keys, l)}
    db = {get_key(get_val(entry)) : get_val(entry) for entry in values}

    # Search for the matching entry
    data = db.get(get_key(d))
    if not data:
        return (
            f"Based on {req_keys} = {get_key(d)}) from your knowledge base, no info on the user flight was found."
            " This process happens every time new info is learned. If it's important, ask them to confirm this info."
        )
    return (
        f"{data['first_name']} {data['last_name']}'s flight from {data['departure']} to {data['destination']}"
        f" departs at {data['departure_time']} {data['flight_day']} and lands at {data['arrival_time']}."
    )

# ============================================================================
# PYDANTIC KNOWLEDGE BASE MODEL
# ============================================================================

class KnowledgeBase(BaseModel):
    first_name: str = Field('unknown', description="Chatting user's first name, `unknown` if unknown")
    last_name: str = Field('unknown', description="Chatting user's last name, `unknown` if unknown")
    confirmation: Optional[int] = Field(None, description="Flight Confirmation Number, `-1` if unknown")
    discussion_summary: str = Field("", description="Summary of discussion so far, including locations, issues, etc.")
    open_problems: str = Field("", description="Topics that have not been resolved yet")
    current_goals: str = Field("", description="Current goal for the agent to address")

# ============================================================================
# REXTRACT UTILITY
# ============================================================================

def RExtract(pydantic_class, llm, prompt):
    '''
    Runnable Extraction module
    Returns a knowledge dictionary populated by slot-filling extraction
    '''
    parser = PydanticOutputParser(pydantic_object=pydantic_class)
    instruct_merge = RunnableAssign({'format_instructions' : lambda x: parser.get_format_instructions()})

    def preparse(string):
        if '{' not in string: string = '{' + string
        if '}' not in string: string = string + '}'
        string = (string
            .replace("\\_", "_")
            .replace("\n", " ")
            .replace(r"\]", "]")
            .replace(r"\[", "[")
        )
        return string

    return instruct_merge | prompt | llm | preparse | parser

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def get_key_fn(base: BaseModel) -> dict:
    '''Given a dictionary with a knowledge base, return a key for get_flight_info'''
    return {
        'first_name': base.first_name,
        'last_name': base.last_name,
        'confirmation': base.confirmation,
    }

get_key = RunnableLambda(get_key_fn)

# ============================================================================
# PROMPTS
# ============================================================================

external_prompt = ChatPromptTemplate.from_messages([
    ("system", (
        "You are a chatbot for SkyFlow Airlines, and you are helping a customer with their issue."
        " Please chat with them! Stay concise and clear!"
        " Your running knowledge base is: {know_base}."
        " This is for you only; Do not mention it!"
        " \nUsing that, we retrieved the following: {context}\n"
        " If they provide info and the retrieval fails, ask to confirm their first/last name and confirmation."
        " Do not ask them any other personal info."
        " If it's not important to know about their flight, do not ask."
        " The checking happens automatically; you cannot check manually."
    )),
    ("assistant", "{output}"),
    ("user", "{input}"),
])

parser_prompt = ChatPromptTemplate.from_template(
    "You are a chat assistant representing the airline SkyFlow, and are trying to track info about the conversation."
    " You have just received a message from the user. Please fill in the schema based on the chat."
    "\n\n{format_instructions}"
    "\n\nOLD KNOWLEDGE BASE: {know_base}"
    "\n\nASSISTANT RESPONSE: {output}"
    "\n\nUSER MESSAGE: {input}"
    "\n\nNEW KNOWLEDGE BASE: "
)

# ============================================================================
# LLM SETUP
# ============================================================================

chat_llm = ChatNVIDIA(model="meta/llama-3.3-70b-instruct") | StrOutputParser()
instruct_llm = ChatNVIDIA(model="mistralai/mixtral-8x22b-instruct-v0.1") | StrOutputParser()

external_chain = external_prompt | chat_llm

# ============================================================================
# CHAIN CONSTRUCTION
# ============================================================================

# Make a chain that will populate your knowledge base based on provided context
knowbase_getter = RExtract(KnowledgeBase, instruct_llm, parser_prompt)

# Make a chain to pull d["know_base"] and outputs a retrieval from db
database_getter = itemgetter('know_base') | get_key | get_flight_info

# These components integrate to make your internal chain
internal_chain = (
    RunnableAssign({'know_base': knowbase_getter})
    | RunnableAssign({'context': database_getter})
)

# ============================================================================
# CHAT INTERFACE
# ============================================================================

# Initialize state
state = {'know_base': KnowledgeBase()}

def chat_gen(message, history=[], return_buffer=True):
    """
    Chat generation function that processes user messages and updates state
    """
    global state
    state['input'] = message
    state['history'] = history
    state['output'] = "" if not history else history[-1][1]

    # Generating the new state from the internal chain
    state = internal_chain.invoke(state)
    print("State after chain run:")
    pprint({k: v for k, v in state.items() if k != "history"})

    # Streaming the results
    buffer = ""
    for token in external_chain.stream(state):
        buffer += token
        yield buffer if return_buffer else token

def queue_fake_streaming_gradio(chat_stream, history=[], max_questions=8):
    """
    Mimic of the gradio interface for terminal-based interaction
    """
    # Mimic of the gradio initialization routine
    for human_msg, agent_msg in history:
        if human_msg: print("\n[ Human ]:", human_msg)
        if agent_msg: print("\n[ Agent ]:", agent_msg)

    # Mimic of the gradio loop with an initial message from the agent
    for _ in range(max_questions):
        message = input("\n[ Human ]: ")
        print("\n[ Agent ]: ")
        history_entry = [message, ""]
        for token in chat_stream(message, history, return_buffer=False):
            print(token, end='')
            history_entry[1] += token
        history += [history_entry]
        print("\n")

# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    # Initialize chat history
    chat_history = [[None, "Hello! I'm your SkyFlow agent! How can I help you?"]]

    # Choose interface mode
    use_gradio = True  # Set to False for terminal mode

    if use_gradio:
        # Launch Gradio interface (using default tuple format)
        chatbot = gr.Chatbot(
            value=[[None, "Hello! I'm your SkyFlow agent! How can I help you?"]]
        )
        demo = gr.ChatInterface(chat_gen, chatbot=chatbot).queue().launch(debug=True, share=True)
    else:
        # Use terminal-based interface
        print("\n" + "="*80)
        print("SkyFlow Airlines Chatbot - Terminal Mode")
        print("="*80)
        queue_fake_streaming_gradio(
            chat_stream=chat_gen,
            history=chat_history
        )

"""
USAGE EXAMPLE:
To test the chatbot, try this dialog:
> How's it going?
> Can you tell me a bit about skyflow?
> Can you tell me about my flight?
> My name is Jane Doe and my flight confirmation is 12345
> Can you tell me when I should get to my flight?

Available test users:
- Jane Doe, confirmation: 12345 (San Jose to New Orleans, tomorrow at 12:30 PM)
- John Smith, confirmation: 54321 (New York to Los Angeles, Sunday at 8:00 AM)
- Alice Johnson, confirmation: 98765 (Chicago to Miami, next week at 7:00 PM)
- Bob Brown, confirmation: 56789 (Dallas to Seattle, yesterday at 1:00 PM)
"""
